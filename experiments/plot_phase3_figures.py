"""Generate publication-grade Springer LNCS vector PDF figures for Phase 3 (Section 5).

Produces:
  1. `experiments/fig_phase3_defense_privacy_rer.pdf` (2-panel: Before-vs-After Live Privacy Collapse + 7-Baseline RER & Storage)
  2. `experiments/fig_phase3_scaling.pdf` (3-panel: Space vs M, Space vs T, Latency Scaling Python vs C++17 p61/p127)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUM_PATH = ROOT / "experiments" / "phase3_summary.json"
OUT_DIR = ROOT / "experiments"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_GRAY = "#7F7F7F"
C_YELLOW = "#E69F00"


def plot_defense_privacy_and_baselines(s: dict) -> None:
    lp = s["live_paired_before_vs_after"]
    b7_a2 = s["baselines_7way"]["A2_multisource_stress_1500"]["methods"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.3), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # --- Panel (a): Before vs After Live Defense on Production Frameworks ---
    items = [
        ("Mem0 B1\nExact (T2)", "shield_mem0_B1_exact", "T2_QA", "undefended_T2_acc"),
        ("Mem0 B1\nPara. (T2)", "shield_mem0_B1_paraphrase", "T2_QA", "undefended_T2_acc"),
        ("Mem0 B1\nTriage (T2)", "shield_mem0_B1_triage", "T2_QA", "undefended_T2_acc"),
        ("Mem0 B2\nEquity (T2)", "shield_mem0_B2_exact", "T2_QA", "undefended_T2_acc"),
        ("Mem0 B3\nLoCoMo (T2)", "shield_mem0_B3_exact", "T2_QA", "undefended_T2_acc"),
        ("Mnemon\nB1 Exact", "shield_mnemon_B1_exact", "T1", "undefended_T1_acc"),
        ("Mnemon\nB2 Equity", "shield_mnemon_B2_exact", "T1", "undefended_T1_acc"),
        ("Mnemon\nB3 LoCoMo", "shield_mnemon_B3_exact", "T1", "undefended_T1_acc"),
    ]
    labels, undef_v, sh_v, sh_lo, sh_hi = [], [], [], [], []
    for lbl, key, metric, u_key in items:
        if key not in lp:
            continue
        d = lp[key]
        st = d[metric]
        labels.append(lbl)
        undef_v.append(d[u_key] * 100.0)
        sh_v.append(st["acc"] * 100.0)
        sh_lo.append((st["acc"] - st["ci95"][0]) * 100.0)
        sh_hi.append((st["ci95"][1] - st["acc"]) * 100.0)

    x = np.arange(len(labels))
    w = 0.37
    ax1.bar(x - w / 2, undef_v, w, color=C_ORANGE, label="Undefended (Phase 2)", edgecolor="black", linewidth=0.5)
    ax1.bar(
        x + w / 2,
        sh_v,
        w,
        yerr=[sh_lo, sh_hi],
        capsize=2.5,
        color=C_GREEN,
        label="With Our Shield (Phase 3)",
        edgecolor="black",
        linewidth=0.5,
    )
    ax1.axhline(50.0, color="black", linestyle="--", linewidth=0.9, label="Random Chance (50%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.0)
    ax1.set_ylim(0, 128)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Observer Accuracy (%) with 95% Cluster CI")
    ax1.set_title("(a) Live Production Defense: Privacy Leakage Eliminated")
    ax1.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.95, fontsize=6.5, columnspacing=0.75, handlelength=1.3)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # --- Panel (b): 7-Baseline Comparison (RER % & Mean Stored Records) on Stress Workload ---
    m_spec = [
        (r"$B_0$" + "\nNone", "B0_NoDefense_LinEra", C_GRAY),
        (r"$B_1$" + "\nM-Prov", "B1_ActiveMultiProv", C_ORANGE),
        (r"$B_2$" + "\nPer-Key", "B2_PerKeyBackup", C_YELLOW),
        (r"$B_3$" + "\nPer-Src", "B3_PerSourceTopK", C_PURPLE),
        (r"$B_4$" + "\nLog", "B4_FullRawLog", "#56B4E9"),
        (r"$B_5$" + "\nUnion", "B5_CandidateUnion", C_BLUE),
        ("Ours\n" + r"$\mathbb{F}_p$", "Ours_FpBasis_p127", C_GREEN),
    ]
    b_labels = [x[0] for x in m_spec]
    rers = [b7_a2[x[1]]["rer"] * 100.0 for x in m_spec]
    recs = [b7_a2[x[1]]["mean_stored"] for x in m_spec]
    cols = [x[2] for x in m_spec]

    x2 = np.arange(len(b_labels))
    bars = ax2.bar(x2, rers, 0.56, color=cols, edgecolor="black", linewidth=0.55)
    for idx_b, (bar, r_val, rec_cnt) in enumerate(zip(bars, rers, recs)):
        ax2.text(
            x2[idx_b],
            r_val + 2.5,
            f"{r_val:.0f}%\n({rec_cnt:.0f} r.)",
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold" if idx_b == len(b_labels) - 1 else "normal",
            color=C_GREEN if idx_b == len(b_labels) - 1 else "black",
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(b_labels, rotation=0, fontsize=6.9)
    ax2.set_ylim(0, 128)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Exact Counterfactual Recovery RER (%)")
    ax2.set_title("(b) 7-Method RER & Stored Recs (M=12, T=40, k=5, b=2)")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout()
    out = OUT_DIR / "fig_phase3_defense_privacy_rer.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {out}")


def plot_scaling(s: dict) -> None:
    sm = s["scaling_space"]["sweep_M"]
    st = s["scaling_space"]["sweep_T"]
    lt = s["scaling_latency"]["configs"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.4, 3.05))

    # --- Panel (a): Space Scaling vs Total Sources M (incl. 28.12 KiB p61 basis matrix!) ---
    mat_p61_kb = (60 * 60 * 8) / 1024.0  # 28.125 KiB at k=20, b=2, d=60
    ms = [r["M"] for r in sm]
    ax1.plot(ms, [r["B4_FullRawLog_kb"] for r in sm], "o--", color=C_GRAY, lw=1.4, ms=4, label=r"$B_4$: Raw Log $O(N)$")
    ax1.plot(ms, [r["B3_PerSourceTopK_kb"] for r in sm], "s-", color=C_ORANGE, lw=1.7, ms=4.5, label=r"$B_3$: Per-Src $O(Mk)$")
    ax1.plot(ms, [r["B2_PerKeyBackup_kb"] for r in sm], "^:", color=C_YELLOW, lw=1.5, ms=4.5, label=r"$B_2$: Per-Key $O(T(b+1))$")
    ax1.plot(ms, [r["Ours_Mergeable_kb"] + mat_p61_kb for r in sm], "d--", color=C_BLUE, lw=1.6, ms=4.5, label=r"Ours Merge Total (+mat)")
    ax1.plot(ms, [r["Ours_Stream_kb"] + mat_p61_kb for r in sm], "v-", color=C_GREEN, lw=1.8, ms=5, label=r"Ours Stream Total (+mat)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Total Sources $M$ ($k=20, b=2, T=10^3$)")
    ax1.set_ylabel("Total Peak RAM (KB, log)")
    ax1.set_title("(a) Total Space vs. Sources $M$")
    ax1.annotate(
        "1,438x total RAM\n(3,333x rec.) vs. $B_3$",
        xy=(10000, 21.34 + mat_p61_kb),
        xytext=(130, 240),
        fontsize=6.5,
        fontweight="bold",
        color=C_GREEN,
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.1),
    )
    ax1.legend(loc="upper left", fontsize=6.1, frameon=True, framealpha=0.92)
    ax1.grid(True, which="both", linestyle=":", alpha=0.4)

    # --- Panel (b): Space Scaling vs Total Unique Keys T (incl. 28.12 KiB p61 basis matrix!) ---
    ts = [r["T"] for r in st]
    ax2.plot(ts, [r["B4_FullRawLog_kb"] for r in st], "o--", color=C_GRAY, lw=1.4, ms=4, label=r"$B_4$: Raw Log $O(N)$")
    ax2.plot(ts, [r["B2_PerKeyBackup_kb"] for r in st], "^-", color=C_ORANGE, lw=1.7, ms=4.5, label=r"$B_2$: Per-Key $O(T(b+1))$")
    ax2.plot(ts, [r["B3_PerSourceTopK_kb"] for r in st], "s:", color=C_PURPLE, lw=1.5, ms=4.5, label=r"$B_3$: Per-Src $O(Mk)$")
    ax2.plot(ts, [r["Ours_Mergeable_kb"] + mat_p61_kb for r in st], "d--", color=C_BLUE, lw=1.6, ms=4.5, label=r"Ours Merge Total (+mat)")
    ax2.plot(ts, [r["Ours_Stream_kb"] + mat_p61_kb for r in st], "v-", color=C_GREEN, lw=1.8, ms=5, label=r"Ours Stream Total (+mat)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Unique Keys $T$ ($k=20, b=2, M=500$)")
    ax2.set_ylabel("Total Peak RAM (KB, log)")
    ax2.set_title("(b) Total Space vs. Keys $T$")
    ax2.annotate(
        "21,571x total RAM\n(50,000x rec.) vs. $B_2$",
        xy=(1000000, 21.34 + mat_p61_kb),
        xytext=(1200, 380),
        fontsize=6.5,
        fontweight="bold",
        color=C_GREEN,
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.1),
    )
    ax2.legend(loc="upper left", fontsize=6.1, frameon=True, framealpha=0.92)
    ax2.grid(True, which="both", linestyle=":", alpha=0.4)

    # --- Panel (c): Latency Scaling vs Dimension d = k*(b+1) (Unified R3.1 C++17 -O3 log!) ---
    r31_path = ROOT / "experiments" / "results_revision_r3" / "r3_1_unified_cpp_bench.json"
    if r31_path.exists():
        r31 = json.loads(r31_path.read_text(encoding="utf-8"))
        lt_sorted = sorted(r31["unified_table10_table12_rows"], key=lambda c: c["dim"])
        dims = [c["dim"] for c in lt_sorted]
        py_vals = [c["py_p50_ms"] for c in lt_sorted]
        c127_vals = [c["fp127_p50_ms"] for c in lt_sorted]
        c61_vals = [c["fp61_p50_ms"] for c in lt_sorted]
        rev_vals = [c["rev_p50_us"] / 1000.0 for c in lt_sorted]
        max_sp = max(c["speedup_py_over_fp61"] for c in lt_sorted)
        last_c61 = c61_vals[-1]
        last_py = py_vals[-1]
        ann_text = f"69.4x at d=600\n(up to {max_sp:.0f}x at d=200)"
        ann_xy = (dims[-1], last_c61)
    else:
        lt_sorted = sorted(lt, key=lambda c: c["dim"])
        dims = [c["dim"] for c in lt_sorted]
        py_vals = [c["compact_py_p50_ms"] for c in lt_sorted]
        c127_vals = [c["compact_c127_p50_ms"] for c in lt_sorted]
        c61_vals = [c["compact_c61_p50_ms"] for c in lt_sorted]
        rev_vals = [c["revoke_rebuild_p50_us"] / 1000.0 for c in lt_sorted]
        ann_text = "97.3x speedup\n(0.41s vs. 39.7s)"
        ann_xy = (600, 407.6)
    ax3.plot(dims, py_vals, "o--", color=C_GRAY, lw=1.5, ms=4.5, label="Pure Python Compact")
    ax3.plot(dims, c127_vals, "s-", color=C_BLUE, lw=1.6, ms=4.5, label=r"C++17 $p_{127}$ Compact")
    ax3.plot(dims, c61_vals, "^-", color=C_GREEN, lw=1.8, ms=5, label=r"C++17 $p_{61}$ Compact")
    ax3.plot(dims, rev_vals, "d:", color=C_ORANGE, lw=1.6, ms=4.5, label="Revoke & Rebuild")
    ax3.set_yscale("log")
    ax3.set_ylim(1.2e-4, 1.8e5)
    ax3.set_xlabel("Basis Dimension $d = k(b+1)$")
    ax3.set_ylabel("P50 Latency (ms, log)")
    ax3.set_title("(c) C++17 Dual-Prime Latency Scaling")
    ax3.annotate(
        ann_text,
        xy=ann_xy,
        xytext=(210, 0.9),
        fontsize=6.6,
        fontweight="bold",
        color=C_GREEN,
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.1),
    )
    ax3.legend(loc="lower right", fontsize=6.2, frameon=True, framealpha=0.95)
    ax3.grid(True, which="both", linestyle=":", alpha=0.4)

    fig.tight_layout()
    out = OUT_DIR / "fig_phase3_scaling.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {out}")


def main() -> None:
    s = json.loads(SUM_PATH.read_text(encoding="utf-8"))
    plot_defense_privacy_and_baselines(s)
    plot_scaling(s)


if __name__ == "__main__":
    main()
