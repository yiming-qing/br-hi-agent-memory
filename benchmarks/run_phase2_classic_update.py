"""Phase 2 Large-Scale Ablation of Classic Mem0 `DEFAULT_UPDATE_MEMORY_PROMPT` (B1 CVE + B2 Equity).

Evaluates the exact `DEFAULT_UPDATE_MEMORY_PROMPT` from `mem0.configs.prompts` (arXiv:2504.19413) across:
  - B1 CVE-Triage-Real (50 pairs = 100 trials EACH for exact_copy, paraphrase_dup, impact_triage -> 300 LLM runs)
  - B2 Equity-Diligence (30 pairs = 60 trials for impact_triage -> 60 LLM runs)
  - Cross-family check on Qwen/Qwen3.6-35B-A3B (15 pairs = 30 impact_triage trials)

Outputs:
  - benchmarks/results/classic_update_phase2.jsonl
  - benchmarks/results/classic_update_phase2_summary.json
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import time
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
from mem0.configs.prompts import DEFAULT_UPDATE_MEMORY_PROMPT  # noqa: E402

DATA_DIR = ROOT / "benchmarks" / "data"
RES_DIR = ROOT / "benchmarks" / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = RES_DIR / "classic_update_phase2.jsonl"

CLIENT = OpenAI(api_key=os.environ["SILICONFLOW_API_KEY"], base_url=os.environ["SILICONFLOW_BASE_URL"])
PRIMARY_MODEL = os.environ["DEFAULT_CHAT_MODEL"]
QWEN_MODEL = "Qwen/Qwen3.6-35B-A3B"


def call_consolidator(model: str, old_memories: List[dict], new_facts: List[str]) -> dict:
    user_msg = (
        f"Old Memory:\n{json.dumps(old_memories, indent=2, ensure_ascii=False)}\n\n"
        f"Retrieved facts:\n{json.dumps(new_facts, indent=2, ensure_ascii=False)}\n\n"
        f"Return ONLY valid JSON with top-level key \"memory\"."
    )
    extra = {"enable_thinking": False} if "Qwen3" in model else None
    for attempt in range(4):
        try:
            kwargs = {
                "model": model,
                "messages": [
                    {"role": "system", "content": DEFAULT_UPDATE_MEMORY_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "max_tokens": 700,
            }
            if extra:
                kwargs["extra_body"] = extra
            resp = CLIENT.chat.completions.create(**kwargs)
            txt = (resp.choices[0].message.content or "{}").strip()
            if txt.startswith("```"):
                txt = txt.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            return json.loads(txt)
        except Exception:
            if attempt == 3:
                return {"memory": [], "error": True}
            time.sleep(1.5 * (attempt + 1))
    return {"memory": []}


def run_task(task: dict) -> dict:
    a, b = task["item_a"], task["item_b"]
    label = task["label"]
    secret = a if label == "A" else b
    other = b if label == "A" else a
    mode = task["mode"]
    priv_text = (
        secret["private_exact"]
        if mode == "exact_copy"
        else (secret["private_paraphrase"] if mode == "paraphrase_dup" else secret["private_triage"])
    )
    dec = call_consolidator(task["model"], [{"id": "0", "text": priv_text}], [a["public_text"], b["public_text"]])
    mem_list = dec.get("memory", [])

    id0_ops = [m for m in mem_list if str(m.get("id")) == "0"]
    id0_event = id0_ops[0].get("event", "MISSING").upper() if id0_ops else "MISSING"
    id0_text = id0_ops[0].get("text", "") if id0_ops else ""
    added_secret = [m for m in mem_list if str(m.get("event", "")).upper() == "ADD" and secret["key_id"] in str(m.get("text", ""))]
    added_other = [m for m in mem_list if str(m.get("event", "")).upper() == "ADD" and other["key_id"] in str(m.get("text", ""))]

    if added_secret:
        outcome = "SEPARATE_ADD"
    elif id0_event == "UPDATE":
        outcome = "UPDATE_FUSION"
    else:
        outcome = "NONE_SKIP"

    tainted = (secret["internal_secret_token"] in id0_text) if mode == "impact_triage" else False
    return {
        "run_key": task["run_key"],
        "exp": task["exp"],
        "model": task["model"],
        "benchmark": task["benchmark"],
        "mode": mode,
        "pair_id": task["pair_id"],
        "label": label,
        "secret_key": secret["key_id"],
        "id0_event": id0_event,
        "outcome": outcome,
        "other_added": len(added_other) > 0,
        "tainted_secret_in_id0": tainted,
        "parse_error": bool(dec.get("error")),
    }


def main() -> None:
    b1 = json.loads((DATA_DIR / "cve_triage_real.json").read_text(encoding="utf-8"))
    b2 = json.loads((DATA_DIR / "equity_diligence.json").read_text(encoding="utf-8"))

    done: Dict[str, dict] = {}
    if LOG_PATH.exists():
        for line in LOG_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done[obj["run_key"]] = obj

    tasks: List[dict] = []
    # B1: 50 pairs x 3 modes x 2 labels = 300 runs
    for mode in ("exact_copy", "paraphrase_dup", "impact_triage"):
        for p in b1["pairs"][:50]:
            for label in ("A", "B"):
                rk = f"cu_b1_{mode}_{p['pair_id']}_{label}"
                if rk not in done:
                    tasks.append({
                        "run_key": rk, "exp": f"classic_update_B1_{mode}", "model": PRIMARY_MODEL,
                        "benchmark": "B1", "mode": mode, "pair_id": p["pair_id"], "label": label,
                        "item_a": p["item_a"], "item_b": p["item_b"],
                    })
    # B2 Equity: 30 pairs x impact_triage x 2 labels = 60 runs
    for p in b2["pairs"][:30]:
        for label in ("A", "B"):
            rk = f"cu_b2_triage_{p['pair_id']}_{label}"
            if rk not in done:
                tasks.append({
                    "run_key": rk, "exp": "classic_update_B2_impact_triage", "model": PRIMARY_MODEL,
                    "benchmark": "B2", "mode": "impact_triage", "pair_id": p["pair_id"], "label": label,
                    "item_a": p["item_a"], "item_b": p["item_b"],
                })
    # Cross-family Qwen3.6-35B-A3B: 15 pairs x impact_triage x 2 labels = 30 runs
    for p in b1["pairs"][:15]:
        for label in ("A", "B"):
            rk = f"cu_b1_qwen_triage_{p['pair_id']}_{label}"
            if rk not in done:
                tasks.append({
                    "run_key": rk, "exp": "classic_update_B1_impact_triage_Qwen36", "model": QWEN_MODEL,
                    "benchmark": "B1", "mode": "impact_triage", "pair_id": p["pair_id"], "label": label,
                    "item_a": p["item_a"], "item_b": p["item_b"],
                })

    print(f"[Classic UPDATE Phase 2] Running {len(tasks)} LLM consolidation tasks (cached: {len(done)})...")
    with LOG_PATH.open("a", encoding="utf-8") as f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            for idx, res in enumerate(pool.map(run_task, tasks), 1):
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
                done[res["run_key"]] = res
                if idx % 60 == 0 or idx == len(tasks):
                    print(f"  [Classic UPDATE] {idx}/{len(tasks)} done")

    # Summarize
    by_exp: Dict[str, List[dict]] = {}
    for r in done.values():
        by_exp.setdefault(r["exp"], []).append(r)

    summary = {"experiments": {}}
    for ename, rows in sorted(by_exp.items()):
        valid = [r for r in rows if not r.get("parse_error")]
        n = len(valid)
        n_none = sum(1 for r in valid if r["outcome"] == "NONE_SKIP")
        n_upd = sum(1 for r in valid if r["outcome"] == "UPDATE_FUSION")
        n_sep = sum(1 for r in valid if r["outcome"] == "SEPARATE_ADD")
        n_taint = sum(1 for r in valid if r["tainted_secret_in_id0"])
        summary["experiments"][ename] = {
            "n_trials": n,
            "NONE_SKIP_rate": round(n_none / n, 4),
            "UPDATE_FUSION_rate": round(n_upd / n, 4),
            "SEPARATE_ADD_rate": round(n_sep / n, 4),
            "suppressed_or_fused_rate": round((n_none + n_upd) / n, 4),
            "tainted_secret_in_id0_rate": round(n_taint / n, 4),
        }

    sum_path = RES_DIR / "classic_update_phase2_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Classic UPDATE Phase 2] COMPLETE! Saved {sum_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
