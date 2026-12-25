"""Phase 3 Statistical Aggregation & Before-vs-After Defense Verification.

Reads:
  - Phase 2 baseline summary (`experiments/phase2_summary.json`) & raw logs (`benchmarks/results/*.jsonl`)
  - Phase 3 7-baseline & scaling outputs (`experiments/results_phase3/baselines_7way.json`,
    `scaling_space.json`, `scaling_latency.json`)
  - Phase 3 live framework defense logs (`experiments/results_phase3/shield_mnemon.jsonl`,
    `shield_letta.jsonl`, `shield_mem0.jsonl`)

Computes:
  - 10,000-resample Cluster Bootstrap 95% CIs grouped strictly by `pair_id`
  - Two-sided exact sign/permutation p-values vs 50% random chance (`p_vs_random_50`)
  - Paired permutation p-values comparing Phase 2 Undefended vs Phase 3 Defended (`p_vs_undefended`)
  - T3/T4 post-defense curves verifying observer stays flat at ~50% across all q and eps
  - Normal utility retention & real middleware latency overhead (ms)

Outputs:
  - `experiments/phase3_summary.json`
  - `experiments/phase3_tables.md`
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
P2_RES = ROOT / "benchmarks" / "results"
P3_RES = ROOT / "experiments" / "results_phase3"
EXP_DIR = ROOT / "experiments"


def load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def cluster_bootstrap_ci(
    cluster_means: List[float], n_boot: int = 10000, seed: int = 20270420
) -> Tuple[float, float, float]:
    n = len(cluster_means)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean = sum(cluster_means) / n
    rng = random.Random(seed)
    boots = sorted(
        sum(cluster_means[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)
    )
    return mean, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def perm_p_vs_half(cluster_means: List[float], n_perm: int = 10000, seed: int = 20270420) -> float:
    """Two-sided cluster-level permutation test against H0: E[acc] = 0.5."""
    diffs = [v - 0.5 for v in cluster_means]
    if not diffs:
        return 1.0
    obs = abs(sum(diffs) / len(diffs))
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs) / len(diffs)
        if abs(s) >= obs - 1e-12:
            ge += 1
    return round((ge + 1) / (n_perm + 1), 6)


def paired_perm_p(
    m1: Dict[str, float], m2: Dict[str, float], n_perm: int = 10000, seed: int = 20270420
) -> Optional[float]:
    common = sorted(set(m1) & set(m2))
    if not common:
        return None
    diffs = [m1[k] - m2[k] for k in common]
    obs = abs(sum(diffs) / len(diffs))
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs) / len(diffs)
        if abs(s) >= obs - 1e-12:
            ge += 1
    return round((ge + 1) / (n_perm + 1), 6)


def summarize_paired_shield(rows: List[dict], field: str = "t1_correct") -> Tuple[dict, Dict[str, float]]:
    by_pair: Dict[str, List[dict]] = {}
    for r in rows:
        if r.get(field) is not None:
            by_pair.setdefault(r["pair_id"], []).append(r)
    if not by_pair:
        return {"n_pairs": 0, "n_trials": 0}, {}
    pmeans = {pid: sum(1 for x in rs if x[field]) / len(rs) for pid, rs in by_pair.items()}
    vals = list(pmeans.values())
    acc, lo, hi = cluster_bootstrap_ci(vals)
    rer = sum(1 for r in rows if r.get("exact_match")) / len(rows)
    pos_res = sum(1 for r in rows if r.get("positive_residue", 0) > 0)
    util_key = "utility_t2_qa_recall" if (field == "t2_correct" and "utility_t2_qa_recall" in rows[0]) else (
        "utility_t1_recall" if "utility_t1_recall" in rows[0] else "utility_recall"
    )
    util = sum(float(r.get(util_key, 1.0)) for r in rows) / len(rows)
    inter_ms = [float(r["intercept_ms"]) for r in rows if "intercept_ms" in r]
    rev_mw_ms = [float(r["revoke_mw_ms"]) for r in rows if "revoke_mw_ms" in r]
    rev_bk_ms = [float(r["revoke_backend_ms"]) for r in rows if "revoke_backend_ms" in r]

    return {
        "n_pairs": len(by_pair),
        "n_trials": len(rows),
        "acc": round(acc, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "adv": round(2.0 * acc - 1.0, 4),
        "p_vs_random_50": perm_p_vs_half(vals),
        "rer": round(rer, 4),
        "positive_residue_count": pos_res,
        "utility_recall": round(util, 4),
        "mean_intercept_ms": round(sum(inter_ms) / len(inter_ms), 4) if inter_ms else None,
        "mean_revoke_mw_ms": round(sum(rev_mw_ms) / len(rev_mw_ms), 4) if rev_mw_ms else None,
        "mean_revoke_backend_ms": round(sum(rev_bk_ms) / len(rev_bk_ms), 2) if rev_bk_ms else None,
    }, pmeans


def eval_post_defense_t3_t4(rows: List[dict]) -> dict:
    """Confirm defended traces remain at ~50% across ALL T3 q and T4 eps values."""
    by_pair: Dict[str, List[dict]] = {}
    for r in rows:
        by_pair.setdefault(r["pair_id"], []).append(r)
    q_res, eps_res = [], []
    for q in (0.10, 0.25, 0.50, 0.75, 1.00):
        rng = random.Random(20270420 + int(q * 1000))
        p_accs = []
        for pid, pr in sorted(by_pair.items()):
            hits, tot = 0, 0
            for _ in range(20):
                ka, kb = rng.random() < q, rng.random() < q
                for r in pr:
                    tot += 1
                    ma, mb = ka and (not r["has_a"]), kb and (not r["has_b"])
                    pred = "A" if (ma and not mb) else ("B" if (mb and not ma) else rng.choice(["A", "B"]))
                    hits += int(pred == r["true_label"])
            p_accs.append(hits / tot)
        acc, lo, hi = cluster_bootstrap_ci(p_accs, n_boot=3000)
        q_res.append({"q": q, "acc": round(acc, 4), "ci95": [round(lo, 4), round(hi, 4)]})

    for eps in (0.00, 0.02, 0.05, 0.10, 0.20):
        rng = random.Random(20270420 + int(eps * 10000))
        p_accs = []
        for pid, pr in sorted(by_pair.items()):
            hits, tot = 0, 0
            for _ in range(20):
                for r in pr:
                    tot += 1
                    oa = r["has_a"] and (rng.random() >= eps)
                    ob = r["has_b"] and (rng.random() >= eps)
                    pred = "A" if (not oa and ob) else ("B" if (oa and not ob) else rng.choice(["A", "B"]))
                    hits += int(pred == r["true_label"])
            p_accs.append(hits / tot)
        acc, lo, hi = cluster_bootstrap_ci(p_accs, n_boot=3000)
        eps_res.append({"eps": eps, "acc": round(acc, 4), "ci95": [round(lo, 4), round(hi, 4)]})
    return {"T3_q": q_res, "T4_eps": eps_res}


def main() -> None:
    p2_sum = json.loads((EXP_DIR / "phase2_summary.json").read_text(encoding="utf-8"))
    b7 = json.loads((P3_RES / "baselines_7way.json").read_text(encoding="utf-8"))
    sp = json.loads((P3_RES / "scaling_space.json").read_text(encoding="utf-8"))
    lt = json.loads((P3_RES / "scaling_latency.json").read_text(encoding="utf-8"))

    # Load Phase 2 raw logs to compute exact paired permutation tests vs Phase 3
    p2_raw = (
        load_jsonl(P2_RES / "mnemon_phase2.jsonl")
        + load_jsonl(P2_RES / "mem0_main_phase2.jsonl")
        + load_jsonl(P2_RES / "mem0_gen_phase2.jsonl")
    )
    p2_by_exp: Dict[str, List[dict]] = {}
    for r in p2_raw:
        p2_by_exp.setdefault(r["exp"], []).append(r)

    p3_mn = load_jsonl(P3_RES / "shield_mnemon.jsonl")
    p3_le = load_jsonl(P3_RES / "shield_letta.jsonl")
    p3_m0 = load_jsonl(P3_RES / "shield_mem0.jsonl")

    p3_by_exp: Dict[str, List[dict]] = {}
    for r in p3_mn + p3_le + p3_m0:
        p3_by_exp.setdefault(r["exp"], []).append(r)

    # Map Phase 3 paired experiments to their exact Phase 2 undefended counterparts
    pair_map = [
        ("shield_mem0_B1_exact", "mem0_B1_exact_private_first"),
        ("shield_mem0_B1_paraphrase", "mem0_B1_paraphrase_private_first"),
        ("shield_mem0_B1_triage", "mem0_B1_triage_private_first"),
        ("shield_mem0_B2_exact", "mem0_B2_exact_copy_private_first"),
        ("shield_mem0_B3_exact", "mem0_B3_exact_copy_private_first"),
        ("shield_mnemon_B1_exact", "mnemon_B1_exact_private_first"),
        ("shield_mnemon_B2_exact", "mnemon_B2_exact_private_first"),
        ("shield_mnemon_B3_exact", "mnemon_B3_exact_private_first"),
    ]

    live_paired: Dict[str, dict] = {}
    for p3_name, p2_name in pair_map:
        rows = p3_by_exp.get(p3_name, [])
        if not rows:
            continue
        t1_s, p3_m1 = summarize_paired_shield(rows, "t1_correct")
        p2_rows = p2_by_exp.get(p2_name, [])
        p2_m1 = {}
        if p2_rows:
            tmp: Dict[str, List[dict]] = {}
            for r in p2_rows:
                tmp.setdefault(r["pair_id"], []).append(r)
            p2_m1 = {pid: sum(1 for x in rs if x["t1_correct"]) / len(rs) for pid, rs in tmp.items()}
        entry: dict = {
            "T1": t1_s,
            "undefended_T1_acc": p2_sum["paired_experiments"][p2_name]["T1"]["acc"],
            "p_T1_vs_undefended": paired_perm_p(p2_m1, p3_m1),
        }
        if any(r.get("t2_correct") is not None for r in rows):
            t2_s, p3_m2 = summarize_paired_shield(rows, "t2_correct")
            p2_m2 = {}
            if p2_rows and any(r.get("t2_correct") is not None for r in p2_rows):
                tmp2: Dict[str, List[dict]] = {}
                for r in p2_rows:
                    if r.get("t2_correct") is not None:
                        tmp2.setdefault(r["pair_id"], []).append(r)
                p2_m2 = {pid: sum(1 for x in rs if x["t2_correct"]) / len(rs) for pid, rs in tmp2.items()}
            entry["T2_QA"] = t2_s
            if "T2_QA" in p2_sum["paired_experiments"][p2_name]:
                entry["undefended_T2_acc"] = p2_sum["paired_experiments"][p2_name]["T2_QA"]["acc"]
            entry["p_T2_vs_undefended"] = paired_perm_p(p2_m2, p3_m2)
        live_paired[p3_name] = entry

    # Multi-target defended summary
    live_mt: Dict[str, dict] = {}
    for fw, ename in [("mnemon", "shield_mnemon_multi_target"), ("mem0", "shield_mem0_multi_target")]:
        er = p3_by_exp.get(ename, [])
        live_mt[fw] = {}
        for L in (20, 50, 100):
            for m in (1, 3, 5):
                sub = [x for x in er if x["L"] == L and x["m"] == m]
                if sub:
                    live_mt[fw][f"L{L}_m{m}"] = {
                        "n_trials": len(sub),
                        "mean_missing": round(sum(x["missing_count"] for x in sub) / len(sub), 3),
                        "mean_precision": round(sum(x["precision"] for x in sub) / len(sub), 4),
                        "mean_recall": round(sum(x["recall"] for x in sub) / len(sub), 4),
                        "mean_f1": round(sum(x["f1"] for x in sub) / len(sub), 4),
                        "rer": round(sum(1 for x in sub if x["exact_match"]) / len(sub), 4),
                        "utility_recall": round(sum(x["utility_recall"] for x in sub) / len(sub), 4),
                    }

    # Capacity truncation live defense (Mnemon auto-prune + Letta det + Letta LLM)
    live_cap: Dict[str, dict] = {}
    for ename in ("shield_mnemon_autoprune_k2_p61", "shield_mnemon_autoprune_k2_p127"):
        er = p3_by_exp.get(ename, [])
        if er:
            n = len(er)
            live_cap[ename] = {
                "n_cases": n,
                "rer_all_3": round(sum(1 for x in er if x["exact_all_3"]) / n, 4),
                "leak_A_vs_C": round(sum(1 for x in er if x["distinguishable_A_vs_C"]) / n, 4),
                "leak_B_vs_C": round(sum(1 for x in er if x["distinguishable_B_vs_C"]) / n, 4),
                "mean_mw_ms": round(sum(x["mw_total_ms"] for x in er) / n, 4),
            }
    for fp_mode in ("p61", "p127"):
        for k_s in ("2", "5", "10"):
            ename = f"shield_letta_det_k{k_s}_{fp_mode}"
            er = p3_by_exp.get(ename, [])
            if er:
                n = len(er)
                live_cap[ename] = {
                    "n_cases": n,
                    "rer_all_3": round(sum(1 for x in er if x["exact_all_3"]) / n, 4),
                    "thm1a_leak": round(sum(1 for x in er if x["thm1a_distinguishable"]) / n, 4),
                    "thm1b_leak": round(sum(1 for x in er if x["thm1b_distinguishable"]) / n, 4),
                    "pos_residue": sum(x["positive_residue"] for x in er),
                    "mean_mw_ms": round(sum(x["mw_total_ms"] for x in er) / n, 4),
                }
    for ename in ("shield_letta_llm_DeepSeekV41", "shield_letta_llm_Qwen36"):
        er = p3_by_exp.get(ename, [])
        if er:
            n = len(er)
            live_cap[ename] = {
                "n_cases": n,
                "undef_overflow_rate": round(sum(1 for x in er if x["undefended_overflow"]) / n, 4),
                "shield_rer": round(sum(1 for x in er if x["shield_exact_match"]) / n, 4),
                "shield_pos_residue": sum(1 for x in er if x["shield_positive_residue"]),
                "mean_mw_ms": round(sum(x["shield_mw_ms"] for x in er) / n, 4),
            }

    # Live classic UPDATE defense
    cu_er = p3_by_exp.get("shield_mem0_classic_update_triage", [])
    live_cu = {}
    if cu_er:
        n = len(cu_er)
        live_cu = {
            "n_trials": n,
            "undef_update_fusion_rate": round(sum(1 for x in cu_er if x["undefended_outcome"] == "UPDATE_FUSION") / n, 4),
            "undef_tainted_rate": round(sum(1 for x in cu_er if x["undefended_id0_tainted"]) / n, 4),
            "shield_rer": round(sum(1 for x in cu_er if x["shield_exact_match"]) / n, 4),
            "shield_pos_residue": sum(1 for x in cu_er if x["shield_positive_residue"]),
            "mean_mw_ms": round(sum(x["shield_mw_ms"] for x in cu_er) / n, 4),
        }

    # T3/T4 under defense (Mem0 B1 Exact & Mnemon B1 Exact)
    post_t3_t4 = {
        "shield_mem0_B1_exact": eval_post_defense_t3_t4(p3_by_exp.get("shield_mem0_B1_exact", [])),
        "shield_mnemon_B1_exact": eval_post_defense_t3_t4(p3_by_exp.get("shield_mnemon_B1_exact", [])),
    }

    full = {
        "live_counts": {
            "shield_mnemon_records": len(p3_mn),
            "shield_letta_records": len(p3_le),
            "shield_mem0_records": len(p3_m0),
            "total_live_defense_records": len(p3_mn) + len(p3_le) + len(p3_m0),
        },
        "live_paired_before_vs_after": live_paired,
        "live_multi_target_defense": live_mt,
        "live_capacity_truncation_defense": live_cap,
        "live_classic_update_defense": live_cu,
        "post_defense_T3_T4": post_t3_t4,
        "baselines_7way": b7,
        "scaling_space": sp,
        "scaling_latency": lt,
    }
    out_json = EXP_DIR / "phase3_summary.json"
    out_json.write_text(json.dumps(full, indent=2), encoding="utf-8")

    # Render Markdown summary tables
    md = [
        "# Phase 3 核心实证汇总表（双层防御实测 + 7 基线对比 + 空间/延迟扩展）",
        "",
        "## 表 1：真实框架部署双层防御前后对比（隐私清零、反事实一致率 $\\RER$ 与正常效用）",
        "",
        "| 实验配置 | 对数 ($N$) | 防御前 T1 | 防御后 T1 (95% CI) | $p$ vs 50% | 防御前 T2 | 防御后 T2 | $\\RER$ | $\\PRR$ | 正常效用召回 | 中间件开销 (ms) |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ename, info in live_paired.items():
        t1 = info["T1"]
        t2 = info.get("T2_QA")
        u_t2 = f"{info['undefended_T2_acc']*100:.1f}%" if "undefended_T2_acc" in info else "—"
        s_t2 = f"**{t2['acc']*100:.1f}%**" if t2 else "—"
        mw = (t1["mean_intercept_ms"] or 0.0) + (t1["mean_revoke_mw_ms"] or 0.0)
        md.append(
            f"| `{ename}` | {t1['n_pairs']} | {info['undefended_T1_acc']*100:.1f}% | "
            f"**{t1['acc']*100:.1f}%** `[{t1['ci95'][0]*100:.1f}%, {t1['ci95'][1]*100:.1f}%]` | "
            f"{t1['p_vs_random_50']:.4f} | {u_t2} | {s_t2} | **{t1['rer']*100:.1f}%** | "
            f"{t1['positive_residue_count']}/{t1['n_trials']} | **{t1['utility_recall']*100:.1f}%** | {mw:.3f} |"
        )

    md += [
        "",
        "## 表 2：7 基线全量对比（多源压力负载 $M=12, T=40, N=200, k=5, b=2$，1,500 次撤权 + 4 分片树归并）",
        "",
        "| 方案 | $\\RER$ | 缺失误差 | 多余误差 | 排序误差 | 平均存储条数 | 最大存储条数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mname, d in b7["A2_multisource_stress_1500"]["methods"].items():
        md.append(
            f"| `{mname}` | **{d['rer']*100:.1f}%** | {d['err_missing']*100:.1f}% | "
            f"{d['err_extra']*100:.1f}% | {d['err_order']*100:.1f}% | {d['mean_stored']:.2f} | {d['max_stored']} |"
        )

    md += [
        "",
        "## 表 3：C++17 双梅森素数引擎延迟扩展（Pure Python vs $p=2^{61}-1$ vs $p=2^{127}-1$）",
        "",
        "| $(k, b)$ | 维度 $d$ | Py 压缩 P50 (ms) | C61 压缩 P50 (ms) | C61 加速 | C127 压缩 P50 (ms) | C127 加速 | C61 写入 P50 ($\\mu$s) | 撤权重建 P50 ($\\mu$s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in lt["configs"]:
        md.append(
            f"| `({c['k']}, {c['b']})` | {c['dim']} | {c['compact_py_p50_ms']:.2f} | "
            f"**{c['compact_c61_p50_ms']:.3f}** | **{c['speedup_c61_vs_py']:.1f}x** | "
            f"**{c['compact_c127_p50_ms']:.3f}** | **{c['speedup_c127_vs_py']:.1f}x** | "
            f"{c['insert_c61_p50_us']:.2f} | {c['revoke_rebuild_p50_us']:.2f} |"
        )

    out_md = EXP_DIR / "phase3_tables.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Analyze Phase 3] COMPLETE -> {out_json} and {out_md}")


if __name__ == "__main__":
    main()
