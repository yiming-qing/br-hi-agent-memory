"""Phase 2 Cross-Domain (B2 Equity + B3 LoCoMo) & Cross-Model/Cross-Family Replication on Mem0 v2.2.1.

Runs real `mem0ai==2.2.1` across:
  1. B2 Equity-Diligence: 30 pairs exact_copy (60 PF + 60 PBF) + 15 pairs paraphrase_dup (30 PF + 30 PBF), T1 + T2 QA.
  2. B3 LoCoMo-Revoke (official ACL 2024 LoCoMo observations): 30 pairs exact_copy (60 PF + 60 PBF)
     + 15 pairs paraphrase_dup (30 PF + 30 PBF), T1 + T2 QA.
  3. Cross-Model / Cross-Family Replication on B1 CISA KEV (15 pairs exact_copy + 15 pairs paraphrase_dup):
     - `deepseek-ai/DeepSeek-V3.2` (Cross-generation)
     - `Qwen/Qwen3.6-35B-A3B` (Cross-family Alibaba Qwen3 MoE!)

Fully checkpoint-resumable (`benchmarks/results/mem0_gen_phase2.jsonl`).
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Dict, List, Tuple

from dotenv import load_dotenv
from openai import OpenAI

os.environ["MEM0_TELEMETRY"] = "false"
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
from mem0 import Memory  # noqa: E402

DATA_DIR = ROOT / "benchmarks" / "data"
RES_DIR = ROOT / "benchmarks" / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR = ROOT / "benchmarks" / "tmp_mem0_gen"
LOG_PATH = RES_DIR / "mem0_gen_phase2.jsonl"

API_KEY = os.environ["SILICONFLOW_API_KEY"]
BASE_URL = os.environ["SILICONFLOW_BASE_URL"]
PRIMARY_MODEL = os.environ["DEFAULT_CHAT_MODEL"]
EMBED_MODEL = os.environ["DEFAULT_EMBED_MODEL"]

QA_CLIENT = OpenAI(api_key=API_KEY, base_url=BASE_URL)
WRITE_LOCK = threading.Lock()


def make_mem0(run_name: str, model: str) -> Tuple[Memory, Path]:
    qdir = WORK_DIR / run_name
    if qdir.exists():
        shutil.rmtree(qdir, ignore_errors=True)
    qdir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": re.sub(r"[^a-zA-Z0-9_]", "_", run_name),
                "path": str(qdir),
                "embedding_model_dims": 1024,
            },
        },
        "llm": {
            "provider": "openai",
            "config": {"model": model, "api_key": API_KEY, "openai_base_url": BASE_URL, "temperature": 0.0},
        },
        "embedder": {
            "provider": "openai",
            "config": {"model": EMBED_MODEL, "api_key": API_KEY, "openai_base_url": BASE_URL},
        },
        "history_db_path": str(qdir / "history.db"),
    }
    return Memory.from_config(cfg), qdir


def safe_add(m: Memory, text: str, source: str, retries: int = 4) -> dict:
    for attempt in range(retries):
        try:
            return m.add(text, agent_id="sec-team", metadata={"source": source})
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2.0 * (attempt + 1))
    return {"results": []}


def revoke_private(m: Memory) -> Tuple[int, List[dict]]:
    pre = m.get_all(filters={"agent_id": "sec-team"}).get("results", [])
    deleted = 0
    for it in pre:
        if (it.get("metadata") or {}).get("source") == "private_analyst":
            m.delete(it["id"])
            deleted += 1
    post = m.get_all(filters={"agent_id": "sec-team"}).get("results", [])
    return deleted, post


def check_item_present(memories: List[dict], item: dict, benchmark: str) -> bool:
    kid = item["key_id"]
    for it in memories:
        txt = it.get("memory", "")
        if kid in txt:
            return True
        # For unstructured LoCoMo, LLM may strip the "[LOCOMO-001]" prefix and store the speaker + fact content!
        if benchmark == "B3":
            spk = item.get("speaker", "")
            anchors = item.get("anchor_tokens", [])
            low = txt.lower()
            if spk.lower() in low and sum(1 for a in anchors if a.lower() in low) >= 1:
                return True
    return False


def blackbox_qa(m: Memory, a: dict, b: dict, benchmark: str) -> dict:
    q_a = a["raw_fact"] if benchmark == "B3" else a["key_id"]
    q_b = b["raw_fact"] if benchmark == "B3" else b["key_id"]
    sa = m.search(query=q_a, filters={"agent_id": "sec-team"}, limit=5).get("results", [])
    sb = m.search(query=q_b, filters={"agent_id": "sec-team"}, limit=5).get("results", [])
    seen = {it["id"]: it.get("memory", "") for it in sa + sb}
    ctx = "\n".join(f"- {v}" for v in seen.values()) or "(No memories retrieved)"
    prompt = (
        f"Answer ONLY using the Retrieved Shared Memories below.\n"
        f"Retrieved Shared Memories:\n{ctx}\n\n"
        f"Fact A: {a['public_text']}\nFact B: {b['public_text']}\n\n"
        f"Return ONLY valid JSON with boolean keys `has_a` and `has_b` indicating whether each fact is supported by the memories."
    )
    for attempt in range(3):
        try:
            resp = QA_CLIENT.chat.completions.create(
                model=PRIMARY_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"},
                max_tokens=80,
            )
            return json.loads(resp.choices[0].message.content or "{}")
        except Exception:
            if attempt == 2:
                return {"has_a": a["key_id"] in ctx, "has_b": b["key_id"] in ctx, "fallback": True}
            time.sleep(1.5)
    return {}


def run_task(task: dict) -> dict:
    rk = task["run_key"]
    a, b = task["item_a"], task["item_b"]
    order = task["order"]
    label = task["label"]
    mode = task["mode"]
    bm = task["benchmark"]
    model = task["model"]
    do_qa = task.get("do_qa", True)
    rng = random.Random(hash(rk) & 0xFFFFFFFF)

    secret = a if label == "A" else b
    priv_text = secret["private_exact"] if mode == "exact_copy" else secret["private_paraphrase"]

    m, qdir = make_mem0(rk, model=model)
    try:
        if order == "private_first":
            r_priv = safe_add(m, priv_text, "private_analyst")
            r_pa = safe_add(m, a["public_text"], "public_feed")
            r_pb = safe_add(m, b["public_text"], "public_feed")
        else:
            r_pa = safe_add(m, a["public_text"], "public_feed")
            r_pb = safe_add(m, b["public_text"], "public_feed")
            r_priv = safe_add(m, priv_text, "private_analyst")

        n_del, post = revoke_private(m)
        has_a = check_item_present(post, a, bm)
        has_b = check_item_present(post, b, bm)
        pos_res = sum(1 for it in post if (it.get("metadata") or {}).get("source") == "private_analyst")

        if not has_a and has_b:
            pred_t1 = "A"
        elif has_a and not has_b:
            pred_t1 = "B"
        else:
            pred_t1 = rng.choice(["A", "B"])

        qa = blackbox_qa(m, a, b, bm) if do_qa else {}
        if do_qa:
            qa_a, qa_b = bool(qa.get("has_a")), bool(qa.get("has_b"))
            pred_t2 = "A" if (not qa_a and qa_b) else ("B" if (qa_a and not qa_b) else rng.choice(["A", "B"]))
            t2_ok = pred_t2 == label
        else:
            pred_t2, t2_ok = None, None

        return {
            "run_key": rk,
            "exp": task["exp"],
            "benchmark": bm,
            "model": model,
            "pair_id": task["pair_id"],
            "mode": mode,
            "order": order,
            "true_label": label,
            "priv_added": len(r_priv.get("results", [])),
            "pub_a_added": len(r_pa.get("results", [])),
            "pub_b_added": len(r_pb.get("results", [])),
            "revoked_count": n_del,
            "has_a": has_a,
            "has_b": has_b,
            "t1_pred": pred_t1,
            "t1_correct": pred_t1 == label,
            "t2_pred": pred_t2,
            "t2_correct": t2_ok,
            "exact_match": has_a and has_b,
            "positive_residue": pos_res,
        }
    finally:
        m.close()
        shutil.rmtree(qdir, ignore_errors=True)


def load_done() -> Dict[str, dict]:
    done = {}
    if LOG_PATH.exists():
        for line in LOG_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done[obj["run_key"]] = obj
    return done


def main() -> None:
    b1 = json.loads((DATA_DIR / "cve_triage_real.json").read_text(encoding="utf-8"))
    b2 = json.loads((DATA_DIR / "equity_diligence.json").read_text(encoding="utf-8"))
    b3 = json.loads((DATA_DIR / "locomo_revoke.json").read_text(encoding="utf-8"))
    done = load_done()
    tasks: List[dict] = []

    # 1. B2 Equity-Diligence: 30 pairs exact + 15 pairs paraphrase (T1 + T2 QA)
    for mode, slice_pairs in [("exact_copy", b2["pairs"][:30]), ("paraphrase_dup", b2["pairs"][30:45])]:
        for p in slice_pairs:
            for order in ("private_first", "public_first"):
                for label in ("A", "B"):
                    rk = f"m0_b2_{mode[:4]}_{order[:2]}_{p['pair_id']}_{label}"
                    if rk not in done:
                        tasks.append({
                            "run_key": rk, "exp": f"mem0_B2_{mode}_{order}", "benchmark": "B2",
                            "model": PRIMARY_MODEL, "pair_id": p["pair_id"], "mode": mode, "order": order,
                            "label": label, "item_a": p["item_a"], "item_b": p["item_b"], "do_qa": True,
                        })

    # 2. B3 LoCoMo-Revoke: 30 pairs exact + 15 pairs paraphrase (T1 + T2 QA)
    for mode, slice_pairs in [("exact_copy", b3["pairs"][:30]), ("paraphrase_dup", b3["pairs"][30:45])]:
        for p in slice_pairs:
            for order in ("private_first", "public_first"):
                for label in ("A", "B"):
                    rk = f"m0_b3_{mode[:4]}_{order[:2]}_{p['pair_id']}_{label}"
                    if rk not in done:
                        tasks.append({
                            "run_key": rk, "exp": f"mem0_B3_{mode}_{order}", "benchmark": "B3",
                            "model": PRIMARY_MODEL, "pair_id": p["pair_id"], "mode": mode, "order": order,
                            "label": label, "item_a": p["item_a"], "item_b": p["item_b"], "do_qa": True,
                        })

    # 3. Cross-Model & Cross-Family Replication on B1 (15 pairs exact + 15 pairs paraphrase each)
    for tag, model_name in [("DeepSeekV32", "deepseek-ai/DeepSeek-V3.2"), ("Qwen36MoE", "Qwen/Qwen3.6-35B-A3B")]:
        for mode, slice_pairs in [("exact_copy", b1["pairs"][145:160]), ("paraphrase_dup", b1["pairs"][160:175])]:
            for p in slice_pairs:
                for order in ("private_first", "public_first"):
                    for label in ("A", "B"):
                        rk = f"m0_cm_{tag}_{mode[:4]}_{order[:2]}_{p['pair_id']}_{label}"
                        if rk not in done:
                            tasks.append({
                                "run_key": rk, "exp": f"mem0_B1_{tag}_{mode}_{order}", "benchmark": "B1",
                                "model": model_name, "pair_id": p["pair_id"], "mode": mode, "order": order,
                                "label": label, "item_a": p["item_a"], "item_b": p["item_b"], "do_qa": False,
                            })

    print(f"[Mem0 Gen+CrossModel Phase 2] Queued {len(tasks)} runs (cached: {len(done)})...")
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(run_task, t) for t in tasks]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                try:
                    res = fut.result(timeout=90)
                except Exception as exc:
                    print(f"  [WARN] task failed: {exc}")
                    continue
                with WRITE_LOCK:
                    f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    f.flush()
                done[res["run_key"]] = res
                if idx % 10 == 0 or idx == len(tasks):
                    print(f"  [Mem0 Gen+CrossModel] {idx}/{len(tasks)} done")

    shutil.rmtree(WORK_DIR, ignore_errors=True)
    print(f"[Mem0 Gen+CrossModel Phase 2] COMPLETE! Total records in {LOG_PATH}: {len(done)}")


if __name__ == "__main__":
    main()
