"""Phase 2 Statistical Analysis, T3 Partial-Catalog & T4 Noise Robustness Curves, and Publication Table Generator.

Reads all frozen Phase 2 JSONL logs under `benchmarks/results/`:
  - `mnemon_phase2.jsonl`
  - `mem0_main_phase2.jsonl`
  - `mem0_gen_phase2.jsonl`
  - `classic_update_phase2.jsonl`
  - `letta_and_controls_phase2.jsonl`

Computes:
  1. 10,000-resample Cluster Bootstrap 95% CIs grouped strictly by independent `pair_id` (zero pseudo-replication).
  2. 10,000-permutation Paired Permutation Tests (Private-First vs Public-First Negative Control, two-sided p-value).
  3. T3 Partial-Catalog Prior Sweep (q in {0.10, 0.25, 0.50, 0.75, 1.00}) on real post-revocation traces.
  4. T4 Noisy Ingestion Drop-Rate Sweep (eps in {0%, 2%, 5%, 10%, 20%}) on BOTH 2-way paired distinguishing
     AND multi-target identification (L in {20, 50, 100}, m in {1, 3, 5}).
  5. Outputs:
     - `experiments/phase2_summary.json` (complete machine-readable numbers)
     - `experiments/phase2_tables.md` (publication-ready Markdown & LaTeX tables)
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "benchmarks" / "results"
EXP_DIR = ROOT / "experiments"
EXP_DIR.mkdir(parents=True, exist_ok=True)


def load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def cluster_bootstrap_ci(
    cluster_means: List[float],
    n_boot: int = 10000,
    seed: int = 20270420,
) -> Tuple[float, float, float]:
    n = len(cluster_means)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean = sum(cluster_means) / n
    rng = random.Random(seed)
    boots = sorted(
        sum(cluster_means[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_boot)
    )
    return mean, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def paired_permutation_pvalue(
    pf_map: Dict[str, float],
    pbf_map: Dict[str, float],
    n_perm: int = 10000,
    seed: int = 20270420,
) -> Optional[float]:
    common = sorted(set(pf_map) & set(pbf_map))
    if not common:
        return None
    diffs = [pf_map[k] - pbf_map[k] for k in common]
    obs = abs(sum(diffs) / len(diffs))
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs) / len(diffs)
        if abs(s) >= obs - 1e-12:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def summarize_paired_exp(rows: List[dict], metric_field: str = "t1_correct") -> dict:
    by_pair: Dict[str, List[dict]] = {}
    for r in rows:
        if r.get(metric_field) is None:
            continue
        by_pair.setdefault(r["pair_id"], []).append(r)
    if not by_pair:
        return {"n_pairs": 0, "n_trials": 0}
    pair_means = {pid: sum(1 for x in rs if x[metric_field]) / len(rs) for pid, rs in by_pair.items()}
    vals = list(pair_means.values())
    acc, lo, hi = cluster_bootstrap_ci(vals)
    adv = 2.0 * acc - 1.0
    pos_res = sum(1 for r in rows if r.get("positive_residue", 0) > 0)
    exact_both = sum(1 for r in rows if (r.get("exact_match") or r.get("exact_both_present")))
    has_metric_fields = any("met_a" in r and "met_b" in r for r in rows)
    metric_both = sum(1 for r in rows if r.get("met_a") and r.get("met_b")) if has_metric_fields else None
    sig_counts: Dict[str, int] = {}
    for r in rows:
        st = r.get("signal_type")
        if st is None:
            st = "whole_item_missing" if (r.get("has_a") != r.get("has_b")) else "none"
        sig_counts[st] = sig_counts.get(st, 0) + 1

    # Compute abstaining precision when a non-"none" signal fires
    fired = [r for r in rows if (r.get("signal_type") not in (None, "none") if "signal_type" in r else (r.get("has_a") != r.get("has_b")))]
    abstain_prec = (sum(1 for r in fired if r.get(metric_field)) / len(fired)) if fired else None

    return {
        "n_pairs": len(by_pair),
        "n_trials": sum(len(rs) for rs in by_pair.values()),
        "acc": round(acc, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "adv": round(adv, 4),
        "exact_both_rate": round(exact_both / len(rows), 4),
        "metric_complete_rate": round(metric_both / len(rows), 4) if metric_both is not None else None,
        "positive_residue_count": pos_res,
        "signal_breakdown": sig_counts,
        "fired_count": len(fired),
        "abstaining_precision": round(abstain_prec, 4) if abstain_prec is not None else None,
        "_pair_means": pair_means,
    }


def eval_t3_partial_catalog(rows: List[dict], q_grid: List[float], seed: int = 20270420) -> List[dict]:
    """T3 Partial-Catalog Observer Sweep over real post-revocation traces.

    Observer independently knows each public catalog item with probability q.
    If observer knows item A and A is missing (or knows B and B is missing), predicts accordingly;
    if observer knows neither or sees no asymmetry among known items, guesses uniformly at random (50%).
    """
    out = []
    by_pair: Dict[str, List[dict]] = {}
    for r in rows:
        by_pair.setdefault(r["pair_id"], []).append(r)

    for q in q_grid:
        rng = random.Random(seed + int(q * 1000))
        # Repeat 20 Monte Carlo catalog-knowledge draws per pair to stabilize pair-level accuracy, then cluster-bootstrap!
        pair_accs: List[float] = []
        for pid, pr in sorted(by_pair.items()):
            hits = 0
            total = 0
            for _ in range(20):
                know_a = rng.random() < q
                know_b = rng.random() < q
                for r in pr:
                    total += 1
                    miss_a = know_a and (not r["has_a"])
                    miss_b = know_b and (not r["has_b"])
                    if miss_a and not miss_b:
                        pred = "A"
                    elif miss_b and not miss_a:
                        pred = "B"
                    else:
                        pred = rng.choice(["A", "B"])
                    if pred == r["true_label"]:
                        hits += 1
            pair_accs.append(hits / total)
        acc, lo, hi = cluster_bootstrap_ci(pair_accs, n_boot=5000, seed=seed)
        out.append({
            "q": q,
            "acc": round(acc, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "adv": round(2.0 * acc - 1.0, 4),
        })
    return out


def eval_t4_noisy_ingestion_paired(rows: List[dict], eps_grid: List[float], seed: int = 20270420) -> List[dict]:
    """T4 Noisy Ingestion Drop-Rate Sweep on real post-revocation traces.

    Each public item independently suffers random ingestion failure with probability eps (becoming missing
    even when not suppressed by the private source).
    """
    out = []
    by_pair: Dict[str, List[dict]] = {}
    for r in rows:
        by_pair.setdefault(r["pair_id"], []).append(r)

    for eps in eps_grid:
        rng = random.Random(seed + int(eps * 10000))
        pair_accs: List[float] = []
        for pid, pr in sorted(by_pair.items()):
            hits = 0
            total = 0
            for _ in range(20):
                for r in pr:
                    total += 1
                    obs_a = r["has_a"] and (rng.random() >= eps)
                    obs_b = r["has_b"] and (rng.random() >= eps)
                    if not obs_a and obs_b:
                        pred = "A"
                    elif obs_a and not obs_b:
                        pred = "B"
                    else:
                        pred = rng.choice(["A", "B"])
                    if pred == r["true_label"]:
                        hits += 1
            pair_accs.append(hits / total)
        acc, lo, hi = cluster_bootstrap_ci(pair_accs, n_boot=5000, seed=seed)
        out.append({
            "eps": eps,
            "acc": round(acc, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "adv": round(2.0 * acc - 1.0, 4),
        })
    return out


def eval_t4_noisy_multitarget(mt_rows: List[dict], eps_grid: List[float], seed: int = 20270420) -> List[dict]:
    """T4 Noise Sweep on real Multi-Target Identification traces (L in {20, 50, 100}, m in {1, 3, 5})."""
    out = []
    for L in (20, 50, 100):
        for m in (1, 3, 5):
            sub = [r for r in mt_rows if r["L"] == L and r["m"] == m]
            if not sub:
                continue
            for eps in eps_grid:
                rng = random.Random(seed + L * 100 + m * 10 + int(eps * 1000))
                precs, recs, f1s = [], [], []
                for r in sub:
                    true_set = set(r["true_secrets"])
                    base_missing = set(r["predicted_missing"])
                    n_non_missing = L - len(base_missing)
                    for _ in range(20):
                        # Random ingestion drops among surviving non-secret public items create false positives!
                        fp_drops = sum(1 for _ in range(n_non_missing) if rng.random() < eps)
                        tp = len(true_set & base_missing)
                        pred_cnt = len(base_missing) + fp_drops
                        prec = tp / pred_cnt if pred_cnt > 0 else 0.0
                        rec = tp / m
                        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                        precs.append(prec)
                        recs.append(rec)
                        f1s.append(f1)
                out.append({
                    "L": L, "m": m, "eps": eps,
                    "random_prec": round(m / L, 4),
                    "precision": round(sum(precs) / len(precs), 4),
                    "recall": round(sum(recs) / len(recs), 4),
                    "f1": round(sum(f1s) / len(f1s), 4),
                })
    return out


def main() -> None:
    mn_rows = load_jsonl(RES_DIR / "mnemon_phase2.jsonl")
    m0_main = load_jsonl(RES_DIR / "mem0_main_phase2.jsonl")
    m0_gen = load_jsonl(RES_DIR / "mem0_gen_phase2.jsonl")
    cu_rows = load_jsonl(RES_DIR / "classic_update_phase2.jsonl")
    lc_rows = load_jsonl(RES_DIR / "letta_and_controls_phase2.jsonl")

    all_paired_sources = mn_rows + m0_main + m0_gen + lc_rows
    by_exp: Dict[str, List[dict]] = {}
    for r in all_paired_sources:
        by_exp.setdefault(r["exp"], []).append(r)

    paired_summaries: Dict[str, dict] = {}
    raw_pair_means: Dict[str, Dict[str, float]] = {}
    raw_pair_means_t2: Dict[str, Dict[str, float]] = {}

    for ename, erows in sorted(by_exp.items()):
        if any(ename.endswith(sfx) for sfx in ("_private_first", "_public_first")):
            s_t1 = summarize_paired_exp(erows, "t1_correct")
            raw_pair_means[ename] = s_t1.pop("_pair_means", {})
            entry = {"T1": s_t1}
            if any(r.get("t2_correct") is not None for r in erows):
                s_t2 = summarize_paired_exp(erows, "t2_correct")
                raw_pair_means_t2[ename] = s_t2.pop("_pair_means", {})
                entry["T2_QA"] = s_t2
            paired_summaries[ename] = entry

    # Compute paired permutation test p-values for every matching (PF, PBF) experiment pair (both T1 and T2_QA)
    perm_tests: Dict[str, Optional[float]] = {}
    for ename in sorted(paired_summaries):
        if ename.endswith("_private_first"):
            base = ename[: -len("_private_first")]
            pbf = base + "_public_first"
            if pbf in raw_pair_means:
                pval = paired_permutation_pvalue(raw_pair_means[ename], raw_pair_means[pbf])
                perm_tests[base] = round(pval, 6) if pval is not None else None
                paired_summaries[ename]["perm_p_vs_public_first"] = perm_tests[base]
            if ename in raw_pair_means_t2 and pbf in raw_pair_means_t2:
                pval_t2 = paired_permutation_pvalue(raw_pair_means_t2[ename], raw_pair_means_t2[pbf])
                paired_summaries[ename]["perm_p_t2_vs_public_first"] = round(pval_t2, 6) if pval_t2 is not None else None

    # Disjoint controls
    disjoint_summary = {}
    for ename in ("mnemon_B1_disjoint", "mem0_B1_disjoint"):
        if ename in by_exp:
            er = by_exp[ename]
            disjoint_summary[ename] = {
                "n_trials": len(er),
                "exact_both_present": sum(1 for r in er if r.get("exact_match")),
                "rate": round(sum(1 for r in er if r.get("exact_match")) / len(er), 4),
            }

    # Multi-target summaries (Mnemon + Mem0)
    mt_summary = {}
    for fw_key, ename in [("mnemon", "mnemon_multi_target"), ("mem0", "mem0_B1_multi_target")]:
        er = by_exp.get(ename, [])
        mt_summary[fw_key] = {}
        for L in (20, 50, 100):
            for m in (1, 3, 5):
                sub = [x for x in er if x["L"] == L and x["m"] == m]
                if sub:
                    mt_summary[fw_key][f"L{L}_m{m}"] = {
                        "n_trials": len(sub),
                        "random_prec": round(m / L, 4),
                        "mean_precision": round(sum(x["precision"] for x in sub) / len(sub), 4),
                        "mean_recall": round(sum(x["recall"] for x in sub) / len(sub), 4),
                        "mean_f1": round(sum(x["f1"] for x in sub) / len(sub), 4),
                    }

    # Capacity truncation (Mnemon M2 + Letta 200 cases + Letta 30 LLM evictions)
    cap_summary = {}
    if "mnemon_capacity_autoprune" in by_exp:
        er = by_exp["mnemon_capacity_autoprune"]
        n = len(er)
        cap_summary["mnemon_autoprune_k2"] = {
            "n_cases": n,
            "total_auto_prunes": sum(x["auto_prunes"] for x in er),
            "native_A_vs_C_leak": round(sum(1 for x in er if x["native_A_vs_C_distinguishable"]) / n, 4),
            "native_B_vs_C_leak": round(sum(1 for x in er if x["native_B_vs_C_distinguishable"]) / n, 4),
            "multiprov_B_vs_C_leak": round(sum(1 for x in er if x["multiprov_B_vs_C_distinguishable"]) / n, 4),
        }
    for k_str in ("2", "5", "10"):
        ek = f"letta_det_k{k_str}"
        if ek in by_exp:
            er = by_exp[ek]
            n = len(er)
            cap_summary[ek] = {
                "n_cases": n,
                "overflow_rejections": sum(x["overflow_rejections"] for x in er),
                "thm1a_b1_leak": round(sum(1 for x in er if x["thm1a_b1_distinguishable"]) / n, 4),
                "thm1b_b0_leak": round(sum(1 for x in er if x["thm1b_b0_distinguishable"]) / n, 4),
                "thm1b_b1_amplified_leak": round(sum(1 for x in er if x["thm1b_b1_distinguishable"]) / n, 4),
            }
    for ename in ("letta_llm_eviction_DeepSeekV41", "letta_llm_eviction_Qwen36"):
        if ename in by_exp:
            er = by_exp[ename]
            n = len(er)
            cap_summary[ename] = {
                "n_cases": n,
                "dropped_or_evicted_rate": round(sum(1 for x in er if x["public_dropped_or_evicted"]) / n, 4),
                "post_revocation_missing_rate": round(sum(1 for x in er if x["post_revocation_missing_public"]) / n, 4),
            }

    # Classic UPDATE consolidation summary
    cu_summary = {}
    cu_by_exp: Dict[str, List[dict]] = {}
    for r in cu_rows:
        cu_by_exp.setdefault(r["exp"], []).append(r)
    for ename, er in sorted(cu_by_exp.items()):
        valid = [r for r in er if not r.get("parse_error")]
        n = len(valid)
        if not n:
            continue
        cu_summary[ename] = {
            "n_trials": n,
            "NONE_SKIP_rate": round(sum(1 for r in valid if r["outcome"] == "NONE_SKIP") / n, 4),
            "UPDATE_FUSION_rate": round(sum(1 for r in valid if r["outcome"] == "UPDATE_FUSION") / n, 4),
            "SEPARATE_ADD_rate": round(sum(1 for r in valid if r["outcome"] == "SEPARATE_ADD") / n, 4),
            "tainted_secret_rate": round(sum(1 for r in valid if r["tainted_secret_in_id0"]) / n, 4),
        }

    # T3 Partial Catalog & T4 Noise Robustness Curves on real Mem0 & Mnemon traces
    q_grid = [0.10, 0.25, 0.50, 0.75, 1.00]
    eps_grid = [0.00, 0.02, 0.05, 0.10, 0.20]
    t3_curves = {
        "mem0_B1_exact": eval_t3_partial_catalog(by_exp.get("mem0_B1_exact_private_first", []), q_grid),
        "mem0_B1_paraphrase": eval_t3_partial_catalog(by_exp.get("mem0_B1_paraphrase_private_first", []), q_grid),
        "mnemon_B1_exact": eval_t3_partial_catalog(by_exp.get("mnemon_B1_exact_private_first", []), q_grid),
    }
    t4_paired = {
        "mem0_B1_exact": eval_t4_noisy_ingestion_paired(by_exp.get("mem0_B1_exact_private_first", []), eps_grid),
        "mem0_B1_paraphrase": eval_t4_noisy_ingestion_paired(by_exp.get("mem0_B1_paraphrase_private_first", []), eps_grid),
        "mnemon_B1_exact": eval_t4_noisy_ingestion_paired(by_exp.get("mnemon_B1_exact_private_first", []), eps_grid),
    }
    t4_multitarget = eval_t4_noisy_multitarget(by_exp.get("mnemon_multi_target", []), [0.00, 0.02, 0.05, 0.10])

    full_summary = {
        "paired_experiments": paired_summaries,
        "disjoint_controls": disjoint_summary,
        "multi_target": mt_summary,
        "capacity_truncation": cap_summary,
        "classic_update_consolidation": cu_summary,
        "T3_partial_catalog_curves": t3_curves,
        "T4_noisy_ingestion_paired": t4_paired,
        "T4_noisy_multitarget_mnemon": t4_multitarget,
    }
    out_json = EXP_DIR / "phase2_summary.json"
    out_json.write_text(json.dumps(full_summary, indent=2), encoding="utf-8")

    # Render concise publication-ready Markdown summary tables
    md = [
        "# Phase 2 核心实证汇总表（自动从原始 JSONL 日志生成）",
        "",
        "## 表 1：配对历史区分实验（T1 视图、T2 黑盒问答、聚类 95% CI 与配对置换检验）",
        "",
        "| 实验配置 | 对数 ($N$) | T1 准确率 | T1 95% CI | T1 优势 $\\Adv$ | T2 黑盒问答准确率 | 正向残留 | 置换检验 $p$ (vs 公开先到) |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for ename, info in sorted(paired_summaries.items()):
        t1 = info["T1"]
        t2 = info.get("T2_QA")
        t2_str = f"{t2['acc']*100:.1f}% (`[{t2['ci95'][0]*100:.1f}%, {t2['ci95'][1]*100:.1f}%]`)" if t2 else "—"
        pval = info.get("perm_p_vs_public_first")
        p_str = f"{pval:.4f}" if pval is not None else "—"
        md.append(
            f"| `{ename}` | {t1['n_pairs']} | **{t1['acc']*100:.1f}%** | "
            f"`[{t1['ci95'][0]*100:.1f}%, {t1['ci95'][1]*100:.1f}%]` | {t1['adv']:+.3f} | "
            f"{t2_str} | {t1['positive_residue_count']} | {p_str} |"
        )

    md += [
        "",
        "## 表 2：大规模目录多目标识别（Precision / Recall / $F_1$）",
        "",
        "| 框架 | 目录规模 $L$ | 目标数 $m$ | 随机基准 Prec | 实测 Precision | 实测 Recall | 实测 $F_1$ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for fw, d in mt_summary.items():
        for key, st in sorted(d.items()):
            L_val, m_val = key.split("_")
            md.append(
                f"| `{fw}` | {L_val[1:]} | {m_val[1:]} | {st['random_prec']*100:.1f}% | "
                f"**{st['mean_precision']*100:.1f}%** | **{st['mean_recall']*100:.1f}%** | **{st['mean_f1']:.3f}** |"
            )

    md += [
        "",
        "## 表 3：Mem0 经典 `UPDATE` 巩固消融（精确副本 / 复述 / 内部排查）",
        "",
        "| 实验配置 | 试验数 | `NONE_SKIP` | `UPDATE_FUSION` | `SEPARATE_ADD` | 保密令牌污染率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for ename, st in cu_summary.items():
        md.append(
            f"| `{ename}` | {st['n_trials']} | {st['NONE_SKIP_rate']*100:.1f}% | "
            f"**{st['UPDATE_FUSION_rate']*100:.1f}%** | {st['SEPARATE_ADD_rate']*100:.1f}% | **{st['tainted_secret_rate']*100:.1f}%** |"
        )

    md += [
        "",
        "## 表 4：写入容量截断与活跃视图多出处泄漏放大验证（Mnemon + Letta）",
        "",
        "```json",
        json.dumps(cap_summary, indent=2),
        "```",
        "",
        "## 表 5：T3 部分目录先验与 T4 随机导入丢包噪声鲁棒性曲线",
        "",
        "### T3 部分目录先验 $q$（Mem0 Exact / Paraphrase & Mnemon Exact）",
        "",
        "| 已知目录比例 $q$ | Mem0 Exact 准确率 (95% CI) | Mem0 Paraphrase 准确率 (95% CI) | Mnemon Exact 准确率 (95% CI) |",
        "|---:|---|---|---|",
    ]
    for idx, q in enumerate(q_grid):
        m_ex = t3_curves["mem0_B1_exact"][idx]
        m_pa = t3_curves["mem0_B1_paraphrase"][idx]
        mn_ex = t3_curves["mnemon_B1_exact"][idx]
        md.append(
            f"| {q*100:.0f}% | {m_ex['acc']*100:.1f}% (`[{m_ex['ci95'][0]*100:.1f}%, {m_ex['ci95'][1]*100:.1f}%]`) | "
            f"{m_pa['acc']*100:.1f}% (`[{m_pa['ci95'][0]*100:.1f}%, {m_pa['ci95'][1]*100:.1f}%]`) | "
            f"{mn_ex['acc']*100:.1f}% (`[{mn_ex['ci95'][0]*100:.1f}%, {mn_ex['ci95'][1]*100:.1f}%]`) |"
        )

    md += [
        "",
        "### T4 随机导入丢包噪声 $\\epsilon$（配对区分准确率）",
        "",
        "| 公开导入丢包率 $\\epsilon$ | Mem0 Exact 准确率 (95% CI) | Mem0 Paraphrase 准确率 (95% CI) | Mnemon Exact 准确率 (95% CI) |",
        "|---:|---|---|---|",
    ]
    for idx, eps in enumerate(eps_grid):
        m_ex = t4_paired["mem0_B1_exact"][idx]
        m_pa = t4_paired["mem0_B1_paraphrase"][idx]
        mn_ex = t4_paired["mnemon_B1_exact"][idx]
        md.append(
            f"| {eps*100:.0f}% | {m_ex['acc']*100:.1f}% (`[{m_ex['ci95'][0]*100:.1f}%, {m_ex['ci95'][1]*100:.1f}%]`) | "
            f"{m_pa['acc']*100:.1f}% (`[{m_pa['ci95'][0]*100:.1f}%, {m_pa['ci95'][1]*100:.1f}%]`) | "
            f"{mn_ex['acc']*100:.1f}% (`[{mn_ex['ci95'][0]*100:.1f}%, {mn_ex['ci95'][1]*100:.1f}%]`) |"
        )

    out_md = EXP_DIR / "phase2_tables.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Analyze Phase 2] COMPLETE! Wrote {out_json} and {out_md}")


if __name__ == "__main__":
    main()
