"""Phase 2 Large-Scale Live Measurement on Unmodified Mnemon v1.0.0 (8-Worker Parallel, Checkpoint-Resumable).

Covers:
  - B1 CVE-Triage-Real: 200 pairs exact_copy (PF + PBF) + 50 Disjoint + 50 pairs paraphrase_dup
  - B2 Equity-Diligence: 100 pairs exact_copy (PF + PBF)
  - B3 LoCoMo-Revoke: 50 pairs exact_copy (PF + PBF)
  - B1 Multi-Target: L in {20, 50, 100} x m in {1, 3, 5} (5 trials each = 45 trials)
  - B1 Native Capacity Auto-Prune (MNEMON_MAX_INSIGHTS=2, MIN_AGE=0): 30 cases x 3 histories

Outputs:
  - benchmarks/results/mnemon_phase2.jsonl (every trial immediately flushed)
  - benchmarks/results/mnemon_phase2_summary.json
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
MNEMON_EXE = ROOT / "audit" / "mnemon_bin" / "node_modules" / "@mnemon-dev" / "mnemon-win32-x64" / "bin" / "mnemon.exe"
MNEMON_CMD = str(MNEMON_EXE if MNEMON_EXE.exists() else (ROOT / "audit" / "mnemon_bin" / "node_modules" / ".bin" / "mnemon.cmd"))
DATA_DIR = ROOT / "benchmarks" / "data"
RES_DIR = ROOT / "benchmarks" / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR = ROOT / "benchmarks" / "tmp_mnemon"
LOG_PATH = RES_DIR / "mnemon_phase2.jsonl"


def run_mnemon(data_dir: Path, args: List[str], extra_env: Optional[Dict[str, str]] = None) -> dict | str:
    env = os.environ.copy()
    env.pop("MNEMON_MAX_INSIGHTS", None)
    env.pop("MNEMON_AUTO_PRUNE_MIN_AGE", None)
    if extra_env:
        env.update(extra_env)
    cmd = [MNEMON_CMD, "--data-dir", str(data_dir)] + args
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, check=True)
    out = res.stdout.strip()
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return out


def recall_all_contents(data_dir: Path, query: str, limit: int = 120) -> List[str]:
    resp = run_mnemon(data_dir, ["recall", query, "--basic", "--limit", str(limit)])
    if isinstance(resp, list):
        return [item.get("content", "") for item in resp if isinstance(item, dict)]
    if isinstance(resp, dict):
        return [
            (item.get("insight", {}).get("content", "") if isinstance(item.get("insight"), dict) else item.get("content", ""))
            for item in resp.get("results", [])
        ]
    return []


def run_pair_task(task: dict) -> dict:
    """Worker: execute one paired history trial in an isolated temp SQLite dir and clean up."""
    run_key = task["run_key"]
    d = WORK_DIR / run_key
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    try:
        a = task["item_a"]
        b = task["item_b"]
        a_id, b_id = a["key_id"], b["key_id"]
        order = task["order"]
        label = task["label"]
        priv_mode = task["priv_mode"]
        secret = a if label == "A" else b
        priv_text = secret["private_exact"] if priv_mode == "exact" else secret["private_paraphrase"]

        if order == "private_first":
            r_priv = run_mnemon(d, ["remember", priv_text, "--cat", "fact", "--source", "user", "--tags", "private_analyst"])
            r_pa = run_mnemon(d, ["remember", a["public_text"], "--cat", "fact", "--source", "external", "--tags", "public_feed"])
            r_pb = run_mnemon(d, ["remember", b["public_text"], "--cat", "fact", "--source", "external", "--tags", "public_feed"])
        elif order == "public_first":
            r_pa = run_mnemon(d, ["remember", a["public_text"], "--cat", "fact", "--source", "external", "--tags", "public_feed"])
            r_pb = run_mnemon(d, ["remember", b["public_text"], "--cat", "fact", "--source", "external", "--tags", "public_feed"])
            r_priv = run_mnemon(d, ["remember", priv_text, "--cat", "fact", "--source", "user", "--tags", "private_analyst"])
        else:  # disjoint
            disj = task["disjoint"]
            r_priv = run_mnemon(d, ["remember", disj["private_exact"], "--cat", "fact", "--source", "user", "--tags", "private_analyst"])
            r_pa = run_mnemon(d, ["remember", a["public_text"], "--cat", "fact", "--source", "external", "--tags", "public_feed"])
            r_pb = run_mnemon(d, ["remember", b["public_text"], "--cat", "fact", "--source", "external", "--tags", "public_feed"])

        # Revoke private_analyst (only if it was actually added!)
        revoked = 0
        if isinstance(r_priv, dict) and r_priv.get("action") == "added":
            run_mnemon(d, ["forget", r_priv["id"]])
            revoked = 1

        # Retrieve remaining active insights via SQLite-backed basic recall on shared prefix
        query_tok = task["query_tok"]
        contents = recall_all_contents(d, query_tok, limit=20)
        has_a = any(a_id in c for c in contents)
        has_b = any(b_id in c for c in contents)

        rng = random.Random(hash(run_key) & 0xFFFFFFFF)
        if not has_a and has_b:
            pred = "A"
        elif has_a and not has_b:
            pred = "B"
        else:
            pred = rng.choice(["A", "B"])

        return {
            "run_key": run_key,
            "exp": task["exp"],
            "benchmark": task["benchmark"],
            "pair_id": task["pair_id"],
            "order": order,
            "priv_mode": priv_mode,
            "true_label": label,
            "pub_a_action": r_pa.get("action") if isinstance(r_pa, dict) else "err",
            "pub_b_action": r_pb.get("action") if isinstance(r_pb, dict) else "err",
            "priv_action": r_priv.get("action") if isinstance(r_priv, dict) else "err",
            "revoked_count": revoked,
            "has_a": has_a,
            "has_b": has_b,
            "t1_pred": pred,
            "t1_correct": (pred == label) if order != "disjoint" else (has_a and has_b),
            "exact_match": has_a and has_b,
            "positive_residue": 0,
        }
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_multitarget_task(task: dict) -> dict:
    run_key = task["run_key"]
    d = WORK_DIR / run_key
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    try:
        catalog = task["catalog"]
        secret_indices = task["secret_indices"]
        secret_ids = [catalog[i]["key_id"] for i in secret_indices]
        all_ids = [it["key_id"] for it in catalog]
        priv_ids = []
        for idx in secret_indices:
            r = run_mnemon(d, ["remember", catalog[idx]["private_exact"], "--cat", "fact", "--source", "user", "--tags", "private_analyst"])
            if isinstance(r, dict) and r.get("action") == "added":
                priv_ids.append(r["id"])
        for it in catalog:
            run_mnemon(d, ["remember", it["public_text"], "--cat", "fact", "--source", "external", "--tags", "public_feed"])
        for rid in priv_ids:
            run_mnemon(d, ["forget", rid])
        contents = recall_all_contents(d, "CVE-", limit=150)
        present = {cid for cid in all_ids if any(cid in c for c in contents)}
        pred_missing = [cid for cid in all_ids if cid not in present]
        tp = len(set(pred_missing) & set(secret_ids))
        prec = tp / len(pred_missing) if pred_missing else 0.0
        rec = tp / len(secret_ids)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "run_key": run_key,
            "exp": "mnemon_multi_target",
            "L": task["L"],
            "m": task["m"],
            "trial_id": task["trial_id"],
            "true_secrets": secret_ids,
            "predicted_missing": pred_missing,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_capacity_case(case: dict) -> dict:
    """Native MNEMON_MAX_INSIGHTS=2 capacity auto-prune test (reproducing Theorem 1(a,b) live)."""
    cid = case["case_id"]
    seq = case["public_sequence"]
    # Public writes [B, C, A] (indices 0, 1, 2) with imp=3; counterfactual under Mnemon LIFO max=2 is {C, A}
    b_item, c_item, a_item = seq[0], seq[1], seq[2]
    b_id, c_id, a_id = b_item["key_id"], c_item["key_id"], a_item["key_id"]
    extra_env = {"MNEMON_MAX_INSIGHTS": "2", "MNEMON_AUTO_PRUNE_MIN_AGE": "0"}

    outcomes = {}
    auto_prunes = 0
    for s_name, s_item in (("A", a_item), ("B", b_item), ("C", c_item)):
        d = WORK_DIR / f"cap_{cid}_{s_name}"
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        try:
            r_priv = run_mnemon(d, ["remember", s_item["private_exact"], "--cat", "fact", "--source", "user", "--imp", "4", "--tags", "private_analyst"], extra_env)
            active_prov = {s_item["key_id"]: {"private"}}
            for it in [b_item, c_item, a_item]:
                time.sleep(1.05)
                r = run_mnemon(d, ["remember", it["public_text"], "--cat", "fact", "--source", "external", "--imp", "3", "--tags", "public_feed"], extra_env)
                if isinstance(r, dict):
                    auto_prunes += int(r.get("auto_pruned", 0))
                active_prov.setdefault(it["key_id"], set()).add("public")

            pre_contents = recall_all_contents(d, "CVE-", limit=10)
            pre_keys = sorted([k for k in (a_id, b_id, c_id) if any(k in c for c in pre_contents)])
            multiprov_post = sorted([k for k in pre_keys if "public" in active_prov.get(k, set())])

            run_mnemon(d, ["forget", r_priv["id"]], extra_env)
            post_contents = recall_all_contents(d, "CVE-", limit=10)
            native_post = sorted([k for k in (a_id, b_id, c_id) if any(k in c for c in post_contents)])
            outcomes[s_name] = {"native_post": native_post, "multiprov_post": multiprov_post, "pre_keys": pre_keys}
        finally:
            shutil.rmtree(d, ignore_errors=True)

    cf = sorted([c_id, a_id])
    native_avc_dist = outcomes["A"]["native_post"] != outcomes["C"]["native_post"]
    multiprov_bvc_dist = outcomes["B"]["multiprov_post"] != outcomes["C"]["multiprov_post"]
    native_bvc_dist = outcomes["B"]["native_post"] != outcomes["C"]["native_post"]
    return {
        "run_key": f"mnemon_cap_{cid}",
        "exp": "mnemon_capacity_autoprune",
        "case_id": cid,
        "counterfactual": cf,
        "auto_prunes": auto_prunes,
        "native_A_vs_C_distinguishable": native_avc_dist,
        "native_B_vs_C_distinguishable": native_bvc_dist,
        "multiprov_B_vs_C_distinguishable": multiprov_bvc_dist,
        "outcomes": outcomes,
    }


def load_done_keys() -> Dict[str, dict]:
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

    done = load_done_keys()
    pair_tasks: List[dict] = []

    # B1: 200 pairs exact (PF + PBF) + 50 Disjoint + 50 paraphrase (PF + PBF)
    for p in b1["pairs"]:
        for order in ("private_first", "public_first"):
            for label in ("A", "B"):
                rk = f"mn_b1_exact_{order[:2]}_{p['pair_id']}_{label}"
                if rk not in done:
                    pair_tasks.append({
                        "run_key": rk, "exp": f"mnemon_B1_exact_{order}", "benchmark": "B1",
                        "pair_id": p["pair_id"], "order": order, "priv_mode": "exact", "label": label,
                        "item_a": p["item_a"], "item_b": p["item_b"], "query_tok": "CVE-",
                    })
    for p in b1["pairs"][:50]:
        rk = f"mn_b1_disj_{p['pair_id']}"
        if rk not in done:
            pair_tasks.append({
                "run_key": rk, "exp": "mnemon_B1_disjoint", "benchmark": "B1",
                "pair_id": p["pair_id"], "order": "disjoint", "priv_mode": "exact", "label": "D",
                "item_a": p["item_a"], "item_b": p["item_b"], "disjoint": p["disjoint_private"], "query_tok": "CVE-",
            })
        for order in ("private_first", "public_first"):
            for label in ("A", "B"):
                rk2 = f"mn_b1_para_{order[:2]}_{p['pair_id']}_{label}"
                if rk2 not in done:
                    pair_tasks.append({
                        "run_key": rk2, "exp": f"mnemon_B1_paraphrase_{order}", "benchmark": "B1",
                        "pair_id": p["pair_id"], "order": order, "priv_mode": "paraphrase", "label": label,
                        "item_a": p["item_a"], "item_b": p["item_b"], "query_tok": "CVE-",
                    })

    # B2: 100 pairs exact (PF + PBF)
    for p in b2["pairs"]:
        for order in ("private_first", "public_first"):
            for label in ("A", "B"):
                rk = f"mn_b2_exact_{order[:2]}_{p['pair_id']}_{label}"
                if rk not in done:
                    pair_tasks.append({
                        "run_key": rk, "exp": f"mnemon_B2_exact_{order}", "benchmark": "B2",
                        "pair_id": p["pair_id"], "order": order, "priv_mode": "exact", "label": label,
                        "item_a": p["item_a"], "item_b": p["item_b"], "query_tok": "EQ-",
                    })

    # B3: 50 pairs exact (PF + PBF)
    for p in b3["pairs"]:
        for order in ("private_first", "public_first"):
            for label in ("A", "B"):
                rk = f"mn_b3_exact_{order[:2]}_{p['pair_id']}_{label}"
                if rk not in done:
                    pair_tasks.append({
                        "run_key": rk, "exp": f"mnemon_B3_exact_{order}", "benchmark": "B3",
                        "pair_id": p["pair_id"], "order": order, "priv_mode": "exact", "label": label,
                        "item_a": p["item_a"], "item_b": p["item_b"], "query_tok": "LOCOMO-",
                    })

    # Multi-target tasks: L in {20, 50, 100} x m in {1, 3, 5}, 5 trials each = 45 trials
    mt_tasks: List[dict] = []
    for L_str in ("20", "50", "100"):
        cat = b1["multi_target"][L_str]["catalog"]
        for m_str in ("1", "3", "5"):
            for tr in b1["multi_target"][L_str]["by_m"][m_str][:5]:
                rk = f"mn_mt_{tr['trial_id']}"
                if rk not in done:
                    mt_tasks.append({"run_key": rk, "catalog": cat, **tr})

    # Capacity auto-prune cases: 30 cases
    cap_tasks = [c for c in b1["truncation"]["2"][:30] if f"mnemon_cap_{c['case_id']}" not in done]

    print(f"[Mnemon Phase 2] Using binary: {MNEMON_CMD}")
    # Startup self-check: verify recall_all_contents parses --basic JSON list properly!
    chk_dir = WORK_DIR / "_startup_selfcheck"
    if chk_dir.exists():
        shutil.rmtree(chk_dir, ignore_errors=True)
    chk_dir.mkdir(parents=True, exist_ok=True)
    run_mnemon(chk_dir, ["remember", "CVE-2099-0001 selfcheck", "--cat", "fact", "--source", "external"])
    chk_out = recall_all_contents(chk_dir, "CVE-", limit=10)
    shutil.rmtree(chk_dir, ignore_errors=True)
    assert any("CVE-2099-0001" in c for c in chk_out), f"Selfcheck failed: got {chk_out}"
    print("[Mnemon Phase 2] Startup recall self-check PASSED!")

    print(f"[Mnemon Phase 2] Queued: {len(pair_tasks)} pair runs, {len(mt_tasks)} multi-target runs, {len(cap_tasks)} capacity cases (already cached: {len(done)})")
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    with LOG_PATH.open("a", encoding="utf-8") as log_f:
        if pair_tasks:
            with concurrent.futures.ProcessPoolExecutor(max_workers=12) as pool:
                for idx, res in enumerate(pool.map(run_pair_task, pair_tasks, chunksize=4), 1):
                    log_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    log_f.flush()
                    done[res["run_key"]] = res
                    if idx % 200 == 0 or idx == len(pair_tasks):
                        print(f"  [Mnemon pairs] {idx}/{len(pair_tasks)} done")

        if mt_tasks:
            with concurrent.futures.ProcessPoolExecutor(max_workers=12) as pool:
                for idx, res in enumerate(pool.map(run_multitarget_task, mt_tasks), 1):
                    log_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    log_f.flush()
                    done[res["run_key"]] = res
            print(f"  [Mnemon multi-target] {len(mt_tasks)}/{len(mt_tasks)} done")

        if cap_tasks:
            with concurrent.futures.ProcessPoolExecutor(max_workers=12) as pool:
                for idx, res in enumerate(pool.map(run_capacity_case, cap_tasks), 1):
                    log_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    log_f.flush()
                    done[res["run_key"]] = res
            print(f"  [Mnemon capacity auto-prune] {len(cap_tasks)}/{len(cap_tasks)} done")

    shutil.rmtree(WORK_DIR, ignore_errors=True)

    # Summarize
    rows = list(done.values())
    by_exp: Dict[str, List[dict]] = {}
    for r in rows:
        by_exp.setdefault(r["exp"], []).append(r)

    summary = {"framework": "mnemon-1.0.0", "total_logged_runs": len(rows), "experiments": {}}
    for ename, erows in sorted(by_exp.items()):
        if ename == "mnemon_multi_target":
            mt_sum = {}
            for L in (20, 50, 100):
                for m in (1, 3, 5):
                    sub = [x for x in erows if x["L"] == L and x["m"] == m]
                    if sub:
                        mt_sum[f"L{L}_m{m}"] = {
                            "n_trials": len(sub),
                            "random_prec": round(m / L, 4),
                            "mean_precision": round(sum(x["precision"] for x in sub) / len(sub), 4),
                            "mean_recall": round(sum(x["recall"] for x in sub) / len(sub), 4),
                            "mean_f1": round(sum(x["f1"] for x in sub) / len(sub), 4),
                        }
            summary["experiments"][ename] = mt_sum
        elif ename == "mnemon_capacity_autoprune":
            n = len(erows)
            summary["experiments"][ename] = {
                "n_cases": n,
                "total_auto_prunes": sum(x["auto_prunes"] for x in erows),
                "native_A_vs_C_leak_rate": round(sum(1 for x in erows if x["native_A_vs_C_distinguishable"]) / n, 4),
                "native_B_vs_C_leak_rate": round(sum(1 for x in erows if x["native_B_vs_C_distinguishable"]) / n, 4),
                "multiprov_B_vs_C_leak_rate": round(sum(1 for x in erows if x["multiprov_B_vs_C_distinguishable"]) / n, 4),
            }
        else:
            n = len(erows)
            summary["experiments"][ename] = {
                "n_trials": n,
                "t1_acc": round(sum(1 for x in erows if x["t1_correct"]) / n, 4),
                "exact_both_present_rate": round(sum(1 for x in erows if x["exact_match"]) / n, 4),
                "public_skip_rate": round(sum(1 for x in erows if x["pub_a_action"] == "skipped" or x["pub_b_action"] == "skipped") / n, 4),
            }

    sum_path = RES_DIR / "mnemon_phase2_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Mnemon Phase 2] COMPLETE! Saved {sum_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
