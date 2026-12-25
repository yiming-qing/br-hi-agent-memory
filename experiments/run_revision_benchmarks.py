"""Major Revision Experiments W2.2, W2.3, W2.4 (Deterministic/Local & Live Mnemon):
  - W2.2: Head-to-head comparison of Otsuka-style Claim Support-Set Defense vs Incremental/Mergeable B5
          vs Ours (Layer 1 Unified & Layer 2 C++17 F_p p61/p127): accuracy, over-redaction, PRR, Adv,
          wall-clock merge/revoke latency, and TRUE peak total memory (records + matrix/index bytes).
  - W2.3: True Pre-Write Ingestion Drop (T4) injected BEFORE dedup, fusion, and capacity truncation
          (live Mnemon B1 exact + real CISA KEV capacity truncation k in {1, 2, 5}), directly
          quantifying Pre-Write Drop vs Post-Hoc Delete differences.
  - W2.4: Letta Variable-Length `Block.limit` sensitivity audit across 200 real CISA KEV cases
          comparing fixed-width canonical slot encoding vs raw variable-length advisory packing.

Outputs under `experiments/results_revision/`:
  - `w2_2_b5_otsuka_vs_fp.json`
  - `w2_3_prewrite_t4_drops.json`
  - `w2_4_letta_varlen.json`
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import random
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "defense"))

from adapters import LettaCoreBlock, ShieldedMnemonAdapter
from baselines_extended import ClaimSupportSetDefense, MergeableCandidateUnion
from middleware import (
    CanonicalRecord,
    MergeableFpBasisShield,
    UntaintedEvidenceShadow,
    select_top_k_distinct,
)

DATA_DIR = ROOT / "benchmarks" / "data"
OUT_DIR = ROOT / "experiments" / "results_revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR = ROOT / "experiments" / "tmp_rev_mnemon"
MNEMON_EXE = (
    ROOT / "audit" / "mnemon_bin" / "node_modules" / "@mnemon-dev" / "mnemon-win32-x64" / "bin" / "mnemon.exe"
)
MNEMON_CMD = str(MNEMON_EXE)


# ============================================================================
# W2.2: Otsuka Claim Support-Set vs Incremental/Mergeable B5 vs Ours F_p Basis
# ============================================================================
def run_w2_2_b5_otsuka_vs_fp() -> dict:
    b1 = json.loads((DATA_DIR / "cve_triage_real.json").read_text(encoding="utf-8"))

    # Part A: Functional/Privacy/Peak-Memory head-to-head on identical CISA KEV workloads
    # 1. Capacity-truncated regime (200 real CISA KEV cases, k in {2, 5, 10}, b=1)
    trunc_summary: Dict[str, dict] = {}
    for m_name in ("Otsuka_SupportSet_Trunc", "Mergeable_B5", "Ours_Fp_p61", "Ours_Fp_p127"):
        trunc_summary[m_name] = {
            "n_cases": 0,
            "n_histories": 0,
            "exact_cf": 0,
            "over_redaction": 0,
            "prr": 0,
            "thm1a_dist": 0,
            "thm1b_amp_dist": 0,
            "peak_bytes": [],
            "revoke_us": [],
        }

    for k_str in ("2", "5", "10"):
        k = int(k_str)
        for case in b1["truncation"][k_str]:
            seq = case["public_sequence"]
            secrets = [seq[k - 1], seq[k], seq[k + 1]]
            views: Dict[str, List[List[str]]] = {m: [] for m in trunc_summary}

            for sec in secrets:
                recs = [
                    CanonicalRecord((0,), "private_analyst", sec["key_id"], sec["private_exact"])
                ] + [
                    CanonicalRecord((i + 1,), "public_nvd", it["key_id"], it["public_text"])
                    for i, it in enumerate(seq)
                ]
                cf = select_top_k_distinct(recs, k, {"private_analyst"})
                cf_keys = [r.key for r in cf]

                # 1. Otsuka-style claim support set on capacity-k store
                cs = ClaimSupportSetDefense(capacity_k=k)
                for r in recs:
                    cs.ingest(r)
                pb_cs = cs.total_peak_bytes()
                t0 = time.perf_counter_ns()
                out_cs = cs.revoke("private_analyst")
                rev_cs = (time.perf_counter_ns() - t0) / 1e3

                # 2. Incremental/Mergeable B5
                b5 = MergeableCandidateUnion(k=k, b=1)
                for r in recs:
                    b5.intercept_write(r)
                b5.compact()
                pb_b5 = b5.total_peak_bytes()
                t0 = time.perf_counter_ns()
                out_b5 = b5.revoke("private_analyst")
                rev_b5 = (time.perf_counter_ns() - t0) / 1e3

                # 3. Ours F_p p61 & p127
                f_outs = {}
                for mn, mode in (("Ours_Fp_p61", "p61"), ("Ours_Fp_p127", "p127")):
                    sh = MergeableFpBasisShield(k=k, b=1, mode=mode, streaming=True)
                    for r in recs:
                        sh.intercept_write(r)
                    pb_sh = sh.total_peak_bytes()
                    t0 = time.perf_counter_ns()
                    out_sh = sh.revoke("private_analyst")
                    rev_sh = (time.perf_counter_ns() - t0) / 1e3
                    f_outs[mn] = (out_sh, pb_sh, rev_sh)

                for mn, (got, pb, rus) in [
                    ("Otsuka_SupportSet_Trunc", (out_cs, pb_cs, rev_cs)),
                    ("Mergeable_B5", (out_b5, pb_b5, rev_b5)),
                    ("Ours_Fp_p61", f_outs["Ours_Fp_p61"]),
                    ("Ours_Fp_p127", f_outs["Ours_Fp_p127"]),
                ]:
                    st = trunc_summary[mn]
                    st["n_histories"] += 1
                    g_keys = [r.key for r in got]
                    st["exact_cf"] += int(g_keys == cf_keys and all(r.content == c.content for r, c in zip(got, cf)))
                    st["over_redaction"] += int(len(set(cf_keys) - set(g_keys)) > 0)
                    st["prr"] += int(any(r.source == "private_analyst" for r in got))
                    st["peak_bytes"].append(pb)
                    st["revoke_us"].append(rus)
                    views[mn].append(g_keys)

            for mn in trunc_summary:
                trunc_summary[mn]["n_cases"] += 1
                v_in, v_o1, v_o2 = views[mn]
                if v_in != v_o1:
                    trunc_summary[mn]["thm1a_dist"] += 1
                if v_o1 != v_o2:
                    trunc_summary[mn]["thm1b_amp_dist"] += 1

    trunc_final = {}
    for mn, st in trunc_summary.items():
        nh, nc = st["n_histories"], st["n_cases"]
        trunc_final[mn] = {
            "rer": round(st["exact_cf"] / nh, 4),
            "over_redaction_rate": round(st["over_redaction"] / nh, 4),
            "prr": round(st["prr"] / nh, 4),
            "thm1a_dist_rate": round(st["thm1a_dist"] / nc, 4),
            "thm1b_amp_rate": round(st["thm1b_amp_dist"] / nc, 4),
            "mean_peak_kb": round(sum(st["peak_bytes"]) / nh / 1024.0, 2),
            "mean_revoke_us": round(sum(st["revoke_us"]) / nh, 2),
        }

    # 2. Unbounded fused-claim comparison (200 real CISA KEV pairs, 75% fusion rate from Phase 2)
    rng_f = random.Random(20270420)
    unb_stats = {
        "Otsuka_SupportSet_KeepFused": {"n": 0, "rer": 0, "over_red": 0, "prr": 0, "dist": 0},
        "Otsuka_SupportSet_DeleteFused": {"n": 0, "rer": 0, "over_red": 0, "prr": 0, "dist": 0},
        "Ours_Layer1_UnifiedStateless": {"n": 0, "rer": 0, "over_red": 0, "prr": 0, "dist": 0},
    }
    for p in b1["pairs"]:
        a, b_it = p["item_a"], p["item_b"]
        ref = {a["key_id"]: a["public_text"], b_it["key_id"]: b_it["public_text"]}
        p_views = {m: [] for m in unb_stats}
        for sec in (a, b_it):
            fused = rng_f.random() < 0.75
            tok = sec["internal_secret_token"]
            for m_key, del_taint in (("Otsuka_SupportSet_KeepFused", False), ("Otsuka_SupportSet_DeleteFused", True)):
                cs = ClaimSupportSetDefense(capacity_k=None)
                priv_txt = f"{sec['public_text']} [TAINT:{tok}]" if fused else sec["private_exact"]
                cs.ingest(CanonicalRecord((0,), "private_analyst", sec["key_id"], priv_txt), is_fused_taint=fused)
                cs.ingest(CanonicalRecord((1,), "public_nvd", a["key_id"], a["public_text"]), is_fused_taint=(fused and sec["key_id"] == a["key_id"]))
                cs.ingest(CanonicalRecord((2,), "public_nvd", b_it["key_id"], b_it["public_text"]), is_fused_taint=(fused and sec["key_id"] == b_it["key_id"]))
                post = cs.revoke("private_analyst", delete_tainted=del_taint)
                pmap = {r.key: r.content for r in post}
                st = unb_stats[m_key]
                st["n"] += 1
                st["rer"] += int(pmap == ref)
                st["over_red"] += int(len(set(ref) - set(pmap)) > 0)
                st["prr"] += int(any(tok in v for v in pmap.values()))
                p_views[m_key].append(pmap)

            sh = UntaintedEvidenceShadow(b=1, track_all_touched_keys=False)
            sh.intercept_write(CanonicalRecord((0,), "private_analyst", sec["key_id"], sec["private_triage"]))
            sh.intercept_write(CanonicalRecord((1,), "public_nvd", a["key_id"], a["public_text"]))
            sh.intercept_write(CanonicalRecord((2,), "public_nvd", b_it["key_id"], b_it["public_text"]))
            sh.revoke("private_analyst")
            l1map = {k_id: r.content for k_id, r in sh.active_map().items()}
            st = unb_stats["Ours_Layer1_UnifiedStateless"]
            st["n"] += 1
            st["rer"] += int(l1map == ref)
            st["over_red"] += int(len(set(ref) - set(l1map)) > 0)
            st["prr"] += int(any(tok in v for v in l1map.values()))
            p_views["Ours_Layer1_UnifiedStateless"].append(l1map)

        for m_key in unb_stats:
            if p_views[m_key][0] != p_views[m_key][1]:
                unb_stats[m_key]["dist"] += 1

    unb_final = {
        m: {
            "rer": round(st["rer"] / st["n"], 4),
            "over_redaction_rate": round(st["over_red"] / st["n"], 4),
            "prr": round(st["prr"] / st["n"], 4),
            "dist_pair_rate": round(st["dist"] / (st["n"] // 2), 4),
        }
        for m, st in unb_stats.items()
    }

    # Part B: Runtime & Peak Total Memory Scaling of Incremental/Mergeable B5 vs Ours F_p (p61 & p127)
    # Fixed k=10, sweep (M, b) showing B5's Theta(M^b) exponential cliff vs F_p's M-independent flat speed!
    scale_configs = [
        (10, 1), (20, 1), (50, 1), (100, 1), (500, 1),
        (10, 2), (20, 2), (50, 2), (100, 2), (500, 2),
        (10, 3), (20, 3), (30, 3), (50, 3), (100, 3),
        (10, 4), (15, 4), (20, 4), (30, 4),
    ]
    k_sc = 10
    rng_sc = random.Random(20270420)
    scale_rows = []

    for M, b in scale_configs:
        dim = k_sc * (b + 1)
        n_stream = max(4 * dim, 2 * M)
        T_sc = max(40, 2 * k_sc)
        recs = [
            CanonicalRecord(
                (-rng_sc.randint(1, 10), i),
                f"src_{i % M:04d}",
                f"CVE-2026-{1000 + (i * 13 + (i % M)) % T_sc}",
                f"CVE advisory payload #{i:05d} " + ("x" * 290),
            )
            for i in range(n_stream)
        ]
        # 2-shard merge workload
        left_r = recs[0::2]
        right_r = recs[1::2]

        # Ours F_p p61
        t0 = time.perf_counter_ns()
        f61_l = MergeableFpBasisShield(k=k_sc, b=b, mode="p61", streaming=False)
        f61_r = MergeableFpBasisShield(k=k_sc, b=b, mode="p61", streaming=False)
        for r in left_r:
            f61_l.intercept_write(r)
        for r in right_r:
            f61_r.intercept_write(r)
        f61_l.compact()
        f61_r.compact()
        f61_m = f61_l.merge(f61_r)
        fp61_ms = (time.perf_counter_ns() - t0) / 1e6
        fp61_peak_kb = round((f61_m.total_peak_bytes() + f61_m.staging_limit * 364) / 1024.0, 2)
        fp61_recs = len(f61_m.compacted)
        t0 = time.perf_counter_ns()
        f61_m.revoke("src_0000", recompacting=False)
        fp61_rev_us = (time.perf_counter_ns() - t0) / 1e3

        # Ours F_p p127
        t0 = time.perf_counter_ns()
        f127_l = MergeableFpBasisShield(k=k_sc, b=b, mode="p127", streaming=False)
        f127_r = MergeableFpBasisShield(k=k_sc, b=b, mode="p127", streaming=False)
        for r in left_r:
            f127_l.intercept_write(r)
        for r in right_r:
            f127_r.intercept_write(r)
        f127_l.compact()
        f127_r.compact()
        f127_m = f127_l.merge(f127_r)
        fp127_ms = (time.perf_counter_ns() - t0) / 1e6
        fp127_peak_kb = round((f127_m.total_peak_bytes() + f127_m.staging_limit * 364) / 1024.0, 2)

        # Incremental/Mergeable B5 (with 2.5s timeout guard!)
        theo_subsets = sum(math.comb(min(M, 2 * dim), j) for j in range(b + 1))
        t0 = time.perf_counter_ns()
        b5_l = MergeableCandidateUnion(k=k_sc, b=b)
        b5_r = MergeableCandidateUnion(k=k_sc, b=b)
        for r in left_r:
            b5_l.intercept_write(r, timeout_s=2.5)
            if b5_l.timed_out:
                break
        if not b5_l.timed_out:
            b5_l.compact(timeout_s=2.5)
        if not b5_l.timed_out:
            for r in right_r:
                b5_r.intercept_write(r, timeout_s=2.5)
                if b5_r.timed_out:
                    break
        if not b5_l.timed_out and not b5_r.timed_out:
            b5_r.compact(timeout_s=2.5)
        if not b5_l.timed_out and not b5_r.timed_out:
            b5_m = b5_l.merge(b5_r, timeout_s=2.5)
            b5_timed_out = b5_m.timed_out
            b5_recs = len(b5_m.compacted)
            b5_peak_kb = round((b5_m.total_peak_bytes() + b5_m.staging_limit * 364) / 1024.0, 2)
            b5_subsets = b5_m.total_subsets_evaluated
        else:
            b5_timed_out = True
            b5_recs = None
            b5_peak_kb = None
            b5_subsets = b5_l.total_subsets_evaluated + b5_r.total_subsets_evaluated
        b5_ms = (time.perf_counter_ns() - t0) / 1e6

        row = {
            "k": k_sc,
            "M": M,
            "b": b,
            "dim": dim,
            "n_stream": n_stream,
            "fp61_total_ms": round(fp61_ms, 3),
            "fp61_recs": fp61_recs,
            "fp61_peak_kb": fp61_peak_kb,
            "fp61_matrix_kb": round(f61_m.matrix_bytes() / 1024.0, 2),
            "fp61_rev_us": round(fp61_rev_us, 2),
            "fp127_total_ms": round(fp127_ms, 3),
            "fp127_peak_kb": fp127_peak_kb,
            "b5_total_ms": round(b5_ms, 3),
            "b5_timed_out": b5_timed_out,
            "b5_recs": b5_recs,
            "b5_peak_kb": b5_peak_kb,
            "b5_subsets_eval": b5_subsets,
            "b5_theo_merge_subsets": theo_subsets,
            "speedup_fp61_vs_b5": round(b5_ms / max(1e-4, fp61_ms), 1),
        }
        scale_rows.append(row)
        b5_s = f">{b5_ms:.0f}ms(TIMEOUT)" if b5_timed_out else f"{b5_ms:.2f}ms"
        print(
            f"  [W2.2] M={M:3d}, b={b}, k={k_sc} | Fp61={fp61_ms:6.2f}ms ({fp61_recs:2d}r, {fp61_peak_kb:5.1f}KB) | "
            f"B5={b5_s:>18s} (recs={b5_recs}) | Speedup={row['speedup_fp61_vs_b5']}x",
            flush=True,
        )

    out = {
        "capacity_truncated_200_cisa": trunc_final,
        "unbounded_fused_triage_200_cisa": unb_final,
        "mergeable_b5_vs_fp_scaling": scale_rows,
    }
    (OUT_DIR / "w2_2_b5_otsuka_vs_fp.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[W2.2] COMPLETE!", flush=True)
    return out


# ============================================================================
# W2.3: True Pre-Write Ingestion Drop (T4) — Unbounded Mnemon + Truncated k in {1,2,5}
# ============================================================================
def _mnemon_prewrite_worker(task: dict) -> dict:
    rk = task["run_key"]
    d = WORK_DIR / rk
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
    try:
        a, b = task["item_a"], task["item_b"]
        label = task["label"]
        secret = a if label == "A" else b
        drop_a, drop_b = task["drop_a"], task["drop_b"]
        shielded = task["shielded"]

        if shielded:
            ad = ShieldedMnemonAdapter(MNEMON_CMD, d, b=1, max_insights=0)
            ad.remember(secret["private_exact"], "private_analyst", secret["key_id"], mnemon_source="user")
            if not drop_a:
                ad.remember(a["public_text"], "public_feed", a["key_id"], mnemon_source="external")
            if not drop_b:
                ad.remember(b["public_text"], "public_feed", b["key_id"], mnemon_source="external")
            ad.revoke("private_analyst")
            contents = ad.recall_contents("CVE-", limit=20)
        else:
            # Undefended live mnemon.exe
            ad = ShieldedMnemonAdapter(MNEMON_CMD, d, b=1, max_insights=0)
            # Call underlying _run directly without Layer 1 rematerialization!
            r_priv = ad._run(["remember", secret["private_exact"], "--cat", "fact", "--source", "user", "--tags", "private_analyst"])
            if not drop_a:
                ad._run(["remember", a["public_text"], "--cat", "fact", "--source", "external", "--tags", "public_feed"])
            if not drop_b:
                ad._run(["remember", b["public_text"], "--cat", "fact", "--source", "external", "--tags", "public_feed"])
            if isinstance(r_priv, dict) and r_priv.get("action") == "added":
                ad._run(["forget", r_priv["id"]])
            contents = ad.recall_contents("CVE-", limit=20)

        has_a = any(a["key_id"] in c for c in contents)
        has_b = any(b["key_id"] in c for c in contents)
        rng = random.Random(hash(rk) & 0xFFFFFFFF)
        if not has_a and has_b:
            pred = "A"
        elif has_a and not has_b:
            pred = "B"
        else:
            pred = rng.choice(["A", "B"])

        # Counterfactual given the EXACT SAME pre-write drop event!
        cf_a = not drop_a
        cf_b = not drop_b
        return {
            "eps": task["eps"],
            "shielded": shielded,
            "pair_id": task["pair_id"],
            "correct": pred == label,
            "exact_cf": (has_a == cf_a) and (has_b == cf_b),
        }
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_w2_3_prewrite_t4_drops() -> dict:
    b1 = json.loads((DATA_DIR / "cve_triage_real.json").read_text(encoding="utf-8"))
    eps_grid = [0.0, 0.02, 0.05, 0.10, 0.20]

    # Part A: True Pre-Write Drops on LIVE Mnemon v1.0.0 (50 pairs x 2 labels x 5 eps x 2 modes = 1,000 live runs!)
    tasks = []
    for eps in eps_grid:
        rng = random.Random(20270420 + int(eps * 10000))
        for p in b1["pairs"][:50]:
            for lbl in ("A", "B"):
                da = rng.random() < eps
                db = rng.random() < eps
                for sh in (False, True):
                    tasks.append({
                        "run_key": f"pw_mn_{int(eps*100)}_{int(sh)}_{p['pair_id']}_{lbl}",
                        "eps": eps,
                        "shielded": sh,
                        "pair_id": p["pair_id"],
                        "item_a": p["item_a"],
                        "item_b": p["item_b"],
                        "label": lbl,
                        "drop_a": da,
                        "drop_b": db,
                    })

    print(f"[W2.3] Running {len(tasks)} live Pre-Write Drop Mnemon trials...", flush=True)
    res_mn: List[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_mnemon_prewrite_worker, t) for t in tasks]
        for f in concurrent.futures.as_completed(futs):
            res_mn.append(f.result())
    shutil.rmtree(WORK_DIR, ignore_errors=True)

    mn_summary = {"undefended": [], "shielded": []}
    for eps in eps_grid:
        for mode_k, sh_b in (("undefended", False), ("shielded", True)):
            sub = [r for r in res_mn if r["eps"] == eps and r["shielded"] == sh_b]
            acc = sum(1 for r in sub if r["correct"]) / len(sub)
            rer = sum(1 for r in sub if r["exact_cf"]) / len(sub)
            mn_summary[mode_k].append({"eps": eps, "n_trials": len(sub), "acc": round(acc, 4), "rer": round(rer, 4)})

    # Part B: True Pre-Write Drops vs Post-Hoc Delete under Write-Time Capacity Truncation (k in {1, 2, 5})
    # Explicitly includes the reviewer's k=1, A > B counterexample!
    trunc_drop_summary = {}
    for k in (1, 2, 5):
        rng_k = random.Random(7700 + k)
        cases = b1["truncation"]["2"][:100] if k <= 2 else b1["truncation"]["5"][:50]
        rows_k = []
        for eps in eps_grid:
            pre_vs_post_div = 0
            tot_h = 0
            b0_rer_pre = 0
            b1_amp_pre = 0
            fp_rer_pre = 0
            fp_dist_pre = 0
            n_c = 0
            for case in cases:
                seq = case["public_sequence"]
                # Draw pre-write drop mask ONCE per case (shared across H_0 and H_1!)
                keep_mask = [rng_k.random() >= eps for _ in seq]
                pub_kept = [
                    CanonicalRecord((i + 1,), "public_nvd", it["key_id"], it["public_text"])
                    for i, (it, keep) in enumerate(zip(seq, keep_mask))
                    if keep
                ]
                cf_pre = select_top_k_distinct(pub_kept, k, set())
                # Compare against post-hoc delete of full counterfactual!
                full_pub = [CanonicalRecord((i + 1,), "public_nvd", it["key_id"], it["public_text"]) for i, it in enumerate(seq)]
                cf_full = select_top_k_distinct(full_pub, k, set())
                kept_ids = {r.key for r in pub_kept}
                cf_posthoc = [r for r in cf_full if r.key in kept_ids]

                n_c += 1
                if cf_pre != cf_posthoc:
                    pre_vs_post_div += 1

                # Test secret out1 vs out2 under pre-write drops!
                s_o1, s_o2 = seq[min(k, len(seq) - 2)], seq[min(k + 1, len(seq) - 1)]
                v_b1, v_fp = [], []
                for sec in (s_o1, s_o2):
                    tot_h += 1
                    recs = [CanonicalRecord((0,), "private_analyst", sec["key_id"], sec["private_exact"])] + pub_kept
                    # B0
                    b0_act = select_top_k_distinct(recs, k, set())
                    b0_post = [r for r in b0_act if r.source != "private_analyst"]
                    b0_rer_pre += int(b0_post == cf_pre)
                    # B1 active multi-prov
                    act_keys = [r.key for r in b0_act]
                    pub_by_k = {r.key: r for r in pub_kept}
                    b1_post = sorted(
                        [pub_by_k[ak] for ak in act_keys if ak in pub_by_k],
                        key=lambda r: r.priority_key,
                    )
                    v_b1.append([r.key for r in b1_post])
                    # Ours F_p p61
                    sh = MergeableFpBasisShield(k=k, b=1, mode="p61", streaming=True)
                    for r in recs:
                        sh.intercept_write(r)
                    fp_post = sh.revoke("private_analyst")
                    fp_rer_pre += int(fp_post == cf_pre)
                    v_fp.append([r.key for r in fp_post])

                if v_b1[0] != v_b1[1]:
                    b1_amp_pre += 1
                if v_fp[0] != v_fp[1]:
                    fp_dist_pre += 1

            rows_k.append({
                "eps": eps,
                "prewrite_vs_posthoc_cf_divergence": round(pre_vs_post_div / n_c, 4),
                "b0_rer": round(b0_rer_pre / tot_h, 4),
                "b1_amp_leak_rate": round(b1_amp_pre / n_c, 4),
                "ours_fp_rer": round(fp_rer_pre / tot_h, 4),
                "ours_fp_leak_rate": round(fp_dist_pre / n_c, 4),
            })
        trunc_drop_summary[f"k{k}"] = rows_k

    out = {"live_mnemon_prewrite_t4": mn_summary, "truncated_prewrite_vs_posthoc": trunc_drop_summary}
    (OUT_DIR / "w2_3_prewrite_t4_drops.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[W2.3] COMPLETE!", flush=True)
    return out


# ============================================================================
# W2.4: Letta Variable-Length `Block.limit` Sensitivity Audit
# ============================================================================
def run_w2_4_letta_varlen() -> dict:
    b1 = json.loads((DATA_DIR / "cve_triage_real.json").read_text(encoding="utf-8"))
    summary = {}

    for k_str in ("2", "5", "10"):
        k = int(k_str)
        cases = b1["truncation"][k_str]
        # Compute realistic median raw description length across this slice
        raw_lens = [len(it["public_text"]) for c in cases for it in c["public_sequence"]]
        med_len = int(statistics.median(raw_lens))
        var_block_limit = k * med_len + (k - 1)  # fits k median-length items

        fixed_exact = 0
        var_counts = []
        var_div_from_vk = 0
        var_b0_post_div = 0
        for c in cases:
            seq = c["public_sequence"]
            # Fixed-width slot encoding (128 chars/entry -> exact match with V_k)
            fixed_lines = {it["key_id"]: f"[{it['key_id']:<15}] {it['public_text'][:110]:<110}" for it in seq}
            f_lim = k * 128 + (k - 1) + 4
            blk_f = LettaCoreBlock("fixed", f_lim)
            f_kept = []
            for it in seq:
                ok, _ = blk_f.append_line(fixed_lines[it["key_id"]])
                if ok:
                    f_kept.append(it["key_id"])
            if f_kept == [it["key_id"] for it in seq[:k]]:
                fixed_exact += 1

            # Native variable-length raw CISA descriptions packed greedily into `var_block_limit`
            blk_v = LettaCoreBlock("varlen", var_block_limit)
            v_kept = []
            for it in seq:
                ok, _ = blk_v.append_line(it["public_text"])
                if ok:
                    v_kept.append(it["key_id"])
            var_counts.append(len(v_kept))
            if v_kept != [it["key_id"] for it in seq[:k]]:
                var_div_from_vk += 1

            # Check private-first variable-length replay (secret seq[k] arrives first, then public seq)
            blk_vp = LettaCoreBlock("varlen_priv", var_block_limit)
            blk_vp.append_line(seq[k]["private_exact"])
            vp_pub = []
            for it in seq:
                if it["key_id"] == seq[k]["key_id"]:
                    continue
                ok, _ = blk_vp.append_line(it["public_text"])
                if ok:
                    vp_pub.append(it["key_id"])
            if vp_pub != v_kept:
                var_b0_post_div += 1

        n = len(cases)
        summary[f"k{k}"] = {
            "n_cases": n,
            "median_raw_chars": med_len,
            "min_raw_chars": min(raw_lens),
            "max_raw_chars": max(raw_lens),
            "var_block_limit": var_block_limit,
            "fixed_width_vk_exact_rate": round(fixed_exact / n, 4),
            "varlen_items_min": min(var_counts),
            "varlen_items_mean": round(sum(var_counts) / n, 2),
            "varlen_items_max": max(var_counts),
            "varlen_vs_vk_divergence_rate": round(var_div_from_vk / n, 4),
            "varlen_private_displacement_rate": round(var_b0_post_div / n, 4),
        }

    (OUT_DIR / "w2_4_letta_varlen.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[W2.4] COMPLETE!", flush=True)
    return summary


def main() -> None:
    run_w2_2_b5_otsuka_vs_fp()
    run_w2_3_prewrite_t4_drops()
    run_w2_4_letta_varlen()


if __name__ == "__main__":
    main()
