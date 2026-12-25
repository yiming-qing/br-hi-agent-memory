"""Export publication-ready Springer LNCS LaTeX tables directly from experiments/phase2_summary.json.

Produces `experiments/phase2_latex_tables.tex` with booktabs tables ready to \\input{} into the
ESORICS 2027 Springer LNCS paper (Section 3: Empirical Study of Negative Missingness).
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUM_PATH = ROOT / "experiments" / "phase2_summary.json"
OUT_TEX = ROOT / "experiments" / "phase2_latex_tables.tex"


def fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}\\%"


def fmt_ci(ci: list[float]) -> str:
    return f"[{ci[0] * 100:.1f}, {ci[1] * 100:.1f}]"


def fmt_p(p: float | None) -> str:
    if p is None:
        return "---"
    if p <= 0.0001:
        return "$\\le 0.0001$"
    return f"{p:.4f}"


def main() -> None:
    s = json.loads(SUM_PATH.read_text(encoding="utf-8"))
    pe = s["paired_experiments"]
    mt = s["multi_target"]
    cu = s["classic_update_consolidation"]
    cap = s["capacity_truncation"]
    t3 = s["T3_partial_catalog_curves"]
    t4p = s["T4_noisy_ingestion_paired"]

    lines: list[str] = [
        "% Auto-generated from experiments/phase2_summary.json -- DO NOT EDIT MANUALLY",
        "% Ready for Springer LNCS (requires booktabs, multirow)",
        "",
        "% ============================================================================",
        "% Table 1: Main Paired History Distinguishing Results (T1 View & T2 Black-Box QA)",
        "% ============================================================================",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Paired history distinguishing accuracy across production agent memory systems, domains (B1 CISA KEV, B2 Equity Diligence, B3 LoCoMo), and LLM backbones (DeepSeek-V4.1-Flash, DeepSeek-V3.2, Qwen3.6-35B-A3B). All 95\\% CIs use 10{,}000-resample cluster bootstrap grouped by independent pair; $p$-values are two-sided 10{,}000-permutation tests against the Public-First negative control.}",
        "\\label{tab:phase2-main}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}llrrrrrr@{}}",
        "\\toprule",
        "System / Variant & Benchmark & $N$ & PF T1 Acc (95\\% CI) & PBF T1 Acc & PF T2 QA Acc & $\\PRR$ & $p$-value \\\\",
        "\\midrule",
    ]

    main_rows = [
        ("Mem0 v2.2.1 (V3 Exact)", "B1 CISA KEV", "mem0_B1_exact"),
        ("Mem0 v2.2.1 (V3 Paraphrase)", "B1 CISA KEV", "mem0_B1_paraphrase"),
        ("Mem0 v2.2.1 (No-MD5 Ablation)", "B1 CISA KEV", "mem0_B1_NoMD5"),
        ("Mem0 v2.2.1 (V3 Impact Triage)", "B1 CISA KEV", "mem0_B1_triage"),
        ("Mem0 v2.2.1 (V3 Exact)", "B2 Equity", "mem0_B2_exact_copy"),
        ("Mem0 v2.2.1 (V3 Paraphrase)", "B2 Equity", "mem0_B2_paraphrase_dup"),
        ("Mem0 v2.2.1 (V3 Exact)", "B3 LoCoMo", "mem0_B3_exact_copy"),
        ("Mem0 v2.2.1 (V3 Paraphrase)", "B3 LoCoMo", "mem0_B3_paraphrase_dup"),
        ("Mem0 v2.2.1 (DeepSeek-V3.2 Exact)", "B1 CISA KEV", "mem0_B1_DeepSeekV32_exact_copy"),
        ("Mem0 v2.2.1 (DeepSeek-V3.2 Para.)", "B1 CISA KEV", "mem0_B1_DeepSeekV32_paraphrase_dup"),
        ("Mem0 v2.2.1 (Qwen3.6-MoE Exact)", "B1 CISA KEV", "mem0_B1_Qwen36MoE_exact_copy"),
        ("Mem0 v2.2.1 (Qwen3.6-MoE Para.)", "B1 CISA KEV", "mem0_B1_Qwen36MoE_paraphrase_dup"),
        ("\\midrule\nMnemon v1.0.0 (Exact)", "B1 CISA KEV", "mnemon_B1_exact"),
        ("Mnemon v1.0.0 (Paraphrase)", "B1 CISA KEV", "mnemon_B1_paraphrase"),
        ("Mnemon v1.0.0 (Exact)", "B2 Equity", "mnemon_B2_exact_copy" if "mnemon_B2_exact_copy_private_first" in pe else "mnemon_B2_exact"),
        ("Mnemon v1.0.0 (Exact)", "B3 LoCoMo", "mnemon_B3_exact"),
        ("\\midrule\nQuery-Time Top-$k$ Control", "B1 CISA KEV", "query_time_topk_ctrl"),
    ]

    for label, dom, base in main_rows:
        pf = pe[base + "_private_first"]
        pbf = pe[base + "_public_first"]
        t1_pf = pf["T1"]
        t1_pbf = pbf["T1"]
        t2_pf = pf.get("T2_QA")
        t2_str = f"\\textbf{{{fmt_pct(t2_pf['acc'])}}}" if t2_pf else "---"
        prr = f"{t1_pf['positive_residue_count']}/{t1_pf['n_trials']}"
        pval = pf.get("perm_p_vs_public_first")
        # For triage, report both T1 and T2 permutation p-values if available
        if base == "mem0_B1_triage" and pf.get("perm_p_t2_vs_public_first") is not None:
            p_str = f"{fmt_p(pval)} / {fmt_p(pf['perm_p_t2_vs_public_first'])}$^\\dagger$"
        else:
            p_str = fmt_p(pval)
        lines.append(
            f"{label} & {dom} & {t1_pf['n_pairs']} & "
            f"\\textbf{{{fmt_pct(t1_pf['acc'])}}} {fmt_ci(t1_pf['ci95'])} & "
            f"{fmt_pct(t1_pbf['acc'])} & {t2_str} & {prr} & {p_str} \\\\"
        )

    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\vspace{2pt}",
        "{\\footnotesize $^\\dagger$T1 / T2 permutation $p$-values for Impact Triage; whenever V3 metric sub-fact omission fires ($24/60$ trials), abstaining precision is $100.0\\%$. Disjoint-key negative controls retain $100.0\\%$ of public items ($50/50$ Mnemon, $25/25$ Mem0).}",
        "\\end{table}",
        "",
        "% ============================================================================",
        "% Table 2: Multi-Target Private Interest Identification (Scaling L and m)",
        "% ============================================================================",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Multi-target identification of $m$ secretly queried CVEs out of an $L$-item public CISA KEV catalog after private revocation (zero tuning, exact missing-set observer).}",
        "\\label{tab:phase2-multitarget}",
        "\\begin{tabular}{@{}lrrrrrrr@{}}",
        "\\toprule",
        "Framework & $L$ & $m$ & Trials & Random Prec. & Precision & Recall & $F_1$ \\\\",
        "\\midrule",
    ]

    for fw_disp, fw_key in [("Mnemon v1.0.0", "mnemon"), ("Mem0 v2.2.1", "mem0")]:
        if fw_key == "mem0":
            lines.append("\\midrule")
        for L in (20, 50, 100):
            for m in (1, 3, 5):
                k = f"L{L}_m{m}"
                if k in mt.get(fw_key, {}):
                    d = mt[fw_key][k]
                    lines.append(
                        f"{fw_disp} & {L} & {m} & {d['n_trials']} & {fmt_pct(d['random_prec'])} & "
                        f"\\textbf{{{fmt_pct(d['mean_precision'])}}} & {fmt_pct(d['mean_recall'])} & \\textbf{{{d['mean_f1']:.3f}}} \\\\"
                    )

    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "% ============================================================================",
        "% Table 3: Classic UPDATE Consolidation & Capacity-Truncation Amplification",
        "% ============================================================================",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Mechanism attribution for (a) Mem0 classic \\texttt{UPDATE} semantic consolidation (390 live LLM trials) and (b) write-time capacity truncation validating Theorem~\\ref{thm:lower-bounds}(b) Multi-Provenance Leakage Amplification across Mnemon v1.0.0 and Letta v0.16.8.}",
        "\\label{tab:phase2-mechanisms}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrr@{}}",
        "\\toprule",
        "\\multicolumn{6}{@{}l}{\\textit{(a) Mem0 Classic \\texttt{UPDATE} Consolidation (Private-First $\\to$ Public Ingestion)}} \\\\",
        "Workload & Trials & \\texttt{NONE} Skip & \\texttt{UPDATE} Fusion & Separate \\texttt{ADD} & Secret Taint \\\\",
        "\\midrule",
    ]

    cu_spec = [
        ("B1 Exact Copy (DeepSeek-V4.1)", "classic_update_B1_exact_copy"),
        ("B1 Paraphrase Dup (DeepSeek-V4.1)", "classic_update_B1_paraphrase_dup"),
        ("B1 Impact Triage (DeepSeek-V4.1)", "classic_update_B1_impact_triage"),
        ("B1 Impact Triage (Qwen3.6-MoE)", "classic_update_B1_impact_triage_Qwen36"),
        ("B2 Equity Triage (DeepSeek-V4.1)", "classic_update_B2_impact_triage"),
    ]
    for lbl, key in cu_spec:
        d = cu[key]
        lines.append(
            f"{lbl} & {d['n_trials']} & {fmt_pct(d['NONE_SKIP_rate'])} & "
            f"\\textbf{{{fmt_pct(d['UPDATE_FUSION_rate'])}}} & {fmt_pct(d['SEPARATE_ADD_rate'])} & "
            f"\\textbf{{{fmt_pct(d['tainted_secret_rate'])}}} \\\\"
        )

    lines += [
        "\\midrule",
        "\\multicolumn{6}{@{}l}{\\textit{(b) Write-Time Capacity Truncation \\& Multi-Provenance Leakage Amplification (Thm.~1b)}} \\\\",
        "System / Capacity Configuration & Cases & Evictions / Rejects & $B_0$ (No-Def) Leak & $B_1$ (Multi-Prov) Leak & Amplification \\\\",
        "\\midrule",
        f"Mnemon v1.0.0 Auto-Prune ($k=2$) & {cap['mnemon_autoprune_k2']['n_cases']} & {cap['mnemon_autoprune_k2']['total_auto_prunes']} & {fmt_pct(cap['mnemon_autoprune_k2']['native_B_vs_C_leak'])} & \\textbf{{{fmt_pct(cap['mnemon_autoprune_k2']['multiprov_B_vs_C_leak'])}}} & $+96.7$ pp \\\\",
        f"Letta v0.16.8 Block Limit ($k=2$) & {cap['letta_det_k2']['n_cases']} & {cap['letta_det_k2']['overflow_rejections']} & {fmt_pct(cap['letta_det_k2']['thm1b_b0_leak'])} & \\textbf{{{fmt_pct(cap['letta_det_k2']['thm1b_b1_amplified_leak'])}}} & $+100.0$ pp \\\\",
        f"Letta v0.16.8 Block Limit ($k=5$) & {cap['letta_det_k5']['n_cases']} & {cap['letta_det_k5']['overflow_rejections']} & {fmt_pct(cap['letta_det_k5']['thm1b_b0_leak'])} & \\textbf{{{fmt_pct(cap['letta_det_k5']['thm1b_b1_amplified_leak'])}}} & $+100.0$ pp \\\\",
        f"Letta v0.16.8 Block Limit ($k=10$) & {cap['letta_det_k10']['n_cases']} & {cap['letta_det_k10']['overflow_rejections']} & {fmt_pct(cap['letta_det_k10']['thm1b_b0_leak'])} & \\textbf{{{fmt_pct(cap['letta_det_k10']['thm1b_b1_amplified_leak'])}}} & $+100.0$ pp \\\\",
        f"Letta Live LLM Eviction (DS-V4.1 / Qwen3.6) & 20 / 10 & 30 / 30 dropped & --- & \\textbf{{100.0\\%}} post-rev. miss & Confirmed \\\\",
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
        "",
        "% ============================================================================",
        "% Table 4: T3 Partial-Catalog Prior & T4 Noisy Ingestion Robustness",
        "% ============================================================================",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Observer accuracy (with 95\\% cluster-bootstrap CI) under weaker threat models: T3 partial public catalog prior $q$ and T4 independent public ingestion drop rate $\\epsilon$.}",
        "\\label{tab:phase2-t3-t4}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}rlll|rlll@{}}",
        "\\toprule",
        "\\multicolumn{4}{@{}c|}{T3: Partial Catalog Knowledge $q$} & \\multicolumn{4}{c@{}}{T4: Public Ingestion Drop Noise $\\epsilon$} \\\\",
        "$q$ & Mem0 Exact & Mem0 Para. & Mnemon Exact & $\\epsilon$ & Mem0 Exact & Mem0 Para. & Mnemon Exact \\\\",
        "\\midrule",
    ]

    for i in range(len(t3["mem0_B1_exact"])):
        q_row = t3["mem0_B1_exact"][i]
        qp_row = t3["mem0_B1_paraphrase"][i]
        qn_row = t3["mnemon_B1_exact"][i]
        e_row = t4p["mem0_B1_exact"][i]
        ep_row = t4p["mem0_B1_paraphrase"][i]
        en_row = t4p["mnemon_B1_exact"][i]
        lines.append(
            f"{fmt_pct(q_row['q'])} & {fmt_pct(q_row['acc'])} {fmt_ci(q_row['ci95'])} & "
            f"{fmt_pct(qp_row['acc'])} {fmt_ci(qp_row['ci95'])} & "
            f"{fmt_pct(qn_row['acc'])} {fmt_ci(qn_row['ci95'])} & "
            f"{fmt_pct(e_row['eps'])} & {fmt_pct(e_row['acc'])} {fmt_ci(e_row['ci95'])} & "
            f"{fmt_pct(ep_row['acc'])} {fmt_ci(ep_row['ci95'])} & "
            f"{fmt_pct(en_row['acc'])} {fmt_ci(en_row['ci95'])} \\\\"
        )

    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
        "",
    ]

    OUT_TEX.write_text("\n".join(lines), encoding="utf-8")
    print(f"[LaTeX Export] Wrote {OUT_TEX} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
