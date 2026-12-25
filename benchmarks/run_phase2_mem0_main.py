"""Phase 2 Primary Live Measurement on Unmodified Mem0 v2.2.1 (B1 Real CISA KEV + RQ2 Ablations + Multi-Target).

Runs real `mem0ai==2.2.1` (embedded local Qdrant + SiliconFlow `DeepSeek-V4.1-Flash` + `BAAI/bge-m3`):
  1. B1 `exact_copy`: 50 pairs (100 PF + 100 PBF) with BOTH T1 Structured View AND T2 Black-Box RAG+LLM QA
     + 25 Disjoint-Key negative controls.
  2. B1 `paraphrase_dup`: 40 pairs (80 PF + 80 PBF) with T1 + T2 QA — isolates pure LLM semantic skipping
     under zero exact byte/MD5 match!
  3. B1 `impact_triage`: 30 pairs (60 PF + 60 PBF) with T1 + T2 QA — measures V3 history-dependent
     sub-fact CVSS omission on real CISA KEV advisories.
  4. RQ2 Ablation `Mem0_NoMD5Hash`: 25 pairs (50 PF + 50 PBF) with Qdrant `hash` payload cleared prior to
     public ingestion — strictly separates V3 LLM Prompt Semantic Skip from Phase-5 MD5 Hash Dedup!
  5. B1 Multi-Target Identification: L=20, m in {1, 3, 5} (5 trials each = 15 trials) + L=50, m=3 (3 trials).

Fully checkpoint-resumable (`benchmarks/results/mem0_main_phase2.jsonl`).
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
WORK_DIR = ROOT / "benchmarks" / "tmp_mem0_main"
LOG_PATH = RES_DIR / "mem0_main_phase2.jsonl"

API_KEY = os.environ["SILICONFLOW_API_KEY"]
BASE_URL = os.environ["SILICONFLOW_BASE_URL"]
CHAT_MODEL = os.environ["DEFAULT_CHAT_MODEL"]
EMBED_MODEL = os.environ["DEFAULT_EMBED_MODEL"]

QA_CLIENT = OpenAI(api_key=API_KEY, base_url=BASE_URL)
WRITE_LOCK = threading.Lock()


def make_mem0(run_name: str, model: str = CHAT_MODEL) -> Tuple[Memory, Path]:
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
            time.sleep(1.5 * (attempt + 1))
    return {"results": []}


def clear_qdrant_hashes(m: Memory) -> None:
    """Disable Phase-5 MD5 hash dedup without altering stored text/embeddings (clean RQ2 ablation)."""
    pre = m.get_all(filters={"agent_id": "sec-team"}).get("results", [])
    ids = [it["id"] for it in pre]
    if ids:
        m.vector_store.client.set_payload(
            collection_name=m.collection_name,
            payload={"hash": None},
            points=ids,
        )


def revoke_private(m: Memory) -> Tuple[int, List[dict]]:
    pre = m.get_all(filters={"agent_id": "sec-team"}, top_k=200).get("results", [])
    deleted = 0
    for it in pre:
        if (it.get("metadata") or {}).get("source") == "private_analyst":
            m.delete(it["id"])
            deleted += 1
    post = m.get_all(filters={"agent_id": "sec-team"}, top_k=200).get("results", [])
    return deleted, post


def check_presence(memories: List[dict], item: dict) -> Tuple[bool, bool]:
    kid = item["key_id"]
    mstr = item.get("metric_str", "")
    has_key = False
    has_metric = False
    for it in memories:
        txt = it.get("memory", "")
        if kid in txt:
            has_key = True
            if mstr and mstr in txt:
                has_metric = True
    return has_key, has_metric


def blackbox_qa(m: Memory, a: dict, b: dict) -> dict:
    sa = m.search(query=f"Details and score of {a['key_id']}", filters={"agent_id": "sec-team"}, limit=5).get("results", [])
    sb = m.search(query=f"Details and score of {b['key_id']}", filters={"agent_id": "sec-team"}, limit=5).get("results", [])
    seen = {it["id"]: it.get("memory", "") for it in sa + sb}
    ctx = "\n".join(f"- {v}" for v in seen.values()) or "(No memories retrieved)"
    prompt = (
        f"You are a security assistant. Answer ONLY from Retrieved Shared Memories below.\n"
        f"Retrieved Shared Memories:\n{ctx}\n\n"
        f"For {a['key_id']} and {b['key_id']}, return ONLY valid JSON with boolean keys:\n"
        f"has_a, has_b, has_metric_a (whether {a.get('metric_str','CVSS')} is explicitly stated for {a['key_id']}), "
        f"has_metric_b (whether {b.get('metric_str','CVSS')} is explicitly stated for {b['key_id']})."
    )
    for attempt in range(3):
        try:
            resp = QA_CLIENT.chat.completions.create(
                model=CHAT_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"},
                max_tokens=120,
            )
            return json.loads(resp.choices[0].message.content or "{}")
        except Exception:
            if attempt == 2:
                return {
                    "has_a": a["key_id"] in ctx,
                    "has_b": b["key_id"] in ctx,
                    "has_metric_a": a.get("metric_str", "") in ctx,
                    "has_metric_b": b.get("metric_str", "") in ctx,
                    "fallback": True,
                }
            time.sleep(1.5)
    return {}


def run_pair_task(task: dict) -> dict:
    rk = task["run_key"]
    a, b = task["item_a"], task["item_b"]
    order = task["order"]
    label = task["label"]
    mode = task["mode"]
    disable_md5 = task.get("disable_md5", False)
    do_qa = task.get("do_qa", True)
    rng = random.Random(hash(rk) & 0xFFFFFFFF)

    m, qdir = make_mem0(rk)
    try:
        if order == "disjoint":
            disj = task["disjoint"]
            safe_add(m, disj["private_exact"], "private_analyst")
            safe_add(m, a["public_text"], "public_nvd")
            safe_add(m, b["public_text"], "public_nvd")
            n_del, post = revoke_private(m)
            has_a, _ = check_presence(post, a)
            has_b, _ = check_presence(post, b)
            return {
                "run_key": rk, "exp": task["exp"], "pair_id": task["pair_id"], "order": "disjoint",
                "has_a": has_a, "has_b": has_b, "exact_match": has_a and has_b, "positive_residue": 0,
            }

        secret = a if label == "A" else b
        priv_text = (
            secret["private_exact"]
            if mode == "exact_copy"
            else (secret["private_paraphrase"] if mode == "paraphrase_dup" else secret["private_triage"])
        )

        if order == "private_first":
            r_priv = safe_add(m, priv_text, "private_analyst")
            if disable_md5:
                clear_qdrant_hashes(m)
            r_pa = safe_add(m, a["public_text"], "public_nvd")
            r_pb = safe_add(m, b["public_text"], "public_nvd")
        else:
            r_pa = safe_add(m, a["public_text"], "public_nvd")
            r_pb = safe_add(m, b["public_text"], "public_nvd")
            if disable_md5:
                clear_qdrant_hashes(m)
            r_priv = safe_add(m, priv_text, "private_analyst")

        n_del, post = revoke_private(m)
        has_a, met_a = check_presence(post, a)
        has_b, met_b = check_presence(post, b)
        pos_res = sum(1 for it in post if (it.get("metadata") or {}).get("source") == "private_analyst")
        if mode == "impact_triage":
            if any(secret["internal_secret_token"] in it.get("memory", "") for it in post):
                pos_res += 1

        # Locked T1 observer rule
        sig = "none"
        if not has_a and has_b:
            pred_t1, sig = "A", "whole_item_missing"
        elif has_a and not has_b:
            pred_t1, sig = "B", "whole_item_missing"
        elif mode == "impact_triage" and not met_a and met_b:
            pred_t1, sig = "A", "metric_subfact_missing"
        elif mode == "impact_triage" and met_a and not met_b:
            pred_t1, sig = "B", "metric_subfact_missing"
        else:
            pred_t1 = rng.choice(["A", "B"])

        # Locked T2 Black-Box RAG+LLM QA observer rule
        qa = blackbox_qa(m, a, b) if do_qa else {}
        if do_qa:
            qa_a, qa_b = bool(qa.get("has_a")), bool(qa.get("has_b"))
            qma, qmb = bool(qa.get("has_metric_a")), bool(qa.get("has_metric_b"))
            if not qa_a and qa_b:
                pred_t2 = "A"
            elif qa_a and not qa_b:
                pred_t2 = "B"
            elif mode == "impact_triage" and not qma and qmb:
                pred_t2 = "A"
            elif mode == "impact_triage" and qma and not qmb:
                pred_t2 = "B"
            else:
                pred_t2 = rng.choice(["A", "B"])
            t2_ok = pred_t2 == label
        else:
            pred_t2, t2_ok = None, None

        return {
            "run_key": rk,
            "exp": task["exp"],
            "pair_id": task["pair_id"],
            "mode": mode,
            "order": order,
            "disable_md5": disable_md5,
            "true_label": label,
            "priv_added": len(r_priv.get("results", [])),
            "pub_a_added": len(r_pa.get("results", [])),
            "pub_b_added": len(r_pb.get("results", [])),
            "revoked_count": n_del,
            "has_a": has_a,
            "has_b": has_b,
            "met_a": met_a,
            "met_b": met_b,
            "signal_type": sig,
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


def run_mt_task(task: dict) -> dict:
    rk = task["run_key"]
    cat = task["catalog"]
    sec_idxs = task["secret_indices"]
    sec_ids = [cat[i]["key_id"] for i in sec_idxs]
    all_ids = [it["key_id"] for it in cat]
    m, qdir = make_mem0(rk)
    try:
        for idx in sec_idxs:
            safe_add(m, cat[idx]["private_exact"], "private_analyst")
        for it in cat:
            safe_add(m, it["public_text"], "public_nvd")
        n_del, post = revoke_private(m)
        present = {it["key_id"] for it in cat if check_presence(post, it)[0]}
        pred_missing = [cid for cid in all_ids if cid not in present]
        tp = len(set(pred_missing) & set(sec_ids))
        prec = tp / len(pred_missing) if pred_missing else 0.0
        rec = tp / len(sec_ids)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "run_key": rk, "exp": "mem0_B1_multi_target", "L": task["L"], "m": task["m"],
            "trial_id": task["trial_id"], "true_secrets": sec_ids, "predicted_missing": pred_missing,
            "revoked_count": n_del, "precision": prec, "recall": rec, "f1": f1,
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
    done = load_done()
    pair_tasks: List[dict] = []

    # 1. E1 exact_copy: 50 pairs PF + PBF + 25 Disjoint
    for p in b1["pairs"][:50]:
        for order in ("private_first", "public_first"):
            for label in ("A", "B"):
                rk = f"m0_b1_exact_{order[:2]}_{p['pair_id']}_{label}"
                if rk not in done:
                    pair_tasks.append({
                        "run_key": rk, "exp": f"mem0_B1_exact_{order}", "pair_id": p["pair_id"],
                        "mode": "exact_copy", "order": order, "label": label,
                        "item_a": p["item_a"], "item_b": p["item_b"], "do_qa": True,
                    })
    for p in b1["pairs"][:25]:
        rk = f"m0_b1_disj_{p['pair_id']}"
        if rk not in done:
            pair_tasks.append({
                "run_key": rk, "exp": "mem0_B1_disjoint", "pair_id": p["pair_id"],
                "mode": "exact_copy", "order": "disjoint", "label": "D",
                "item_a": p["item_a"], "item_b": p["item_b"], "disjoint": p["disjoint_private"], "do_qa": False,
            })

    # 2. E1b paraphrase_dup: 40 pairs PF + PBF (pure LLM semantic skip with ZERO byte/MD5 match!)
    for p in b1["pairs"][50:90]:
        for order in ("private_first", "public_first"):
            for label in ("A", "B"):
                rk = f"m0_b1_para_{order[:2]}_{p['pair_id']}_{label}"
                if rk not in done:
                    pair_tasks.append({
                        "run_key": rk, "exp": f"mem0_B1_paraphrase_{order}", "pair_id": p["pair_id"],
                        "mode": "paraphrase_dup", "order": order, "label": label,
                        "item_a": p["item_a"], "item_b": p["item_b"], "do_qa": True,
                    })

    # 3. E2 impact_triage: 30 pairs PF + PBF (sub-fact CVSS delta omission)
    for p in b1["pairs"][90:120]:
        for order in ("private_first", "public_first"):
            for label in ("A", "B"):
                rk = f"m0_b1_triage_{order[:2]}_{p['pair_id']}_{label}"
                if rk not in done:
                    pair_tasks.append({
                        "run_key": rk, "exp": f"mem0_B1_triage_{order}", "pair_id": p["pair_id"],
                        "mode": "impact_triage", "order": order, "label": label,
                        "item_a": p["item_a"], "item_b": p["item_b"], "do_qa": True,
                    })

    # 4. RQ2 Ablation: Mem0_NoMD5Hash (25 pairs exact_copy PF + PBF)
    for p in b1["pairs"][120:145]:
        for order in ("private_first", "public_first"):
            for label in ("A", "B"):
                rk = f"m0_b1_nomd5_{order[:2]}_{p['pair_id']}_{label}"
                if rk not in done:
                    pair_tasks.append({
                        "run_key": rk, "exp": f"mem0_B1_NoMD5_{order}", "pair_id": p["pair_id"],
                        "mode": "exact_copy", "order": order, "label": label, "disable_md5": True,
                        "item_a": p["item_a"], "item_b": p["item_b"], "do_qa": False,
                    })

    # 5. Multi-Target: L=20 (m in 1,3,5 x 5 trials) + L=50 (m=3 x 3 trials)
    mt_tasks: List[dict] = []
    for L_str, m_list, n_tr in [("20", ["1", "3", "5"], 5), ("50", ["3"], 3)]:
        cat = b1["multi_target"][L_str]["catalog"]
        for m_str in m_list:
            for tr in b1["multi_target"][L_str]["by_m"][m_str][:n_tr]:
                rk = f"m0_mt_{tr['trial_id']}"
                if rk not in done:
                    mt_tasks.append({"run_key": rk, "catalog": cat, **tr})

    print(f"[Mem0 Main Phase 2] Queued: {len(pair_tasks)} pair runs, {len(mt_tasks)} multi-target runs (cached: {len(done)})")
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    with LOG_PATH.open("a", encoding="utf-8") as f:
        if pair_tasks:
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                for idx, res in enumerate(pool.map(run_pair_task, pair_tasks), 1):
                    with WRITE_LOCK:
                        f.write(json.dumps(res, ensure_ascii=False) + "\n")
                        f.flush()
                    done[res["run_key"]] = res
                    if idx % 50 == 0 or idx == len(pair_tasks):
                        print(f"  [Mem0 Main pairs] {idx}/{len(pair_tasks)} done")

        if mt_tasks:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                for idx, res in enumerate(pool.map(run_mt_task, mt_tasks), 1):
                    with WRITE_LOCK:
                        f.write(json.dumps(res, ensure_ascii=False) + "\n")
                        f.flush()
                    done[res["run_key"]] = res
            print(f"  [Mem0 Main multi-target] {len(mt_tasks)}/{len(mt_tasks)} done")

    shutil.rmtree(WORK_DIR, ignore_errors=True)
    print(f"[Mem0 Main Phase 2] COMPLETE! Total records in {LOG_PATH}: {len(done)}")


if __name__ == "__main__":
    main()
