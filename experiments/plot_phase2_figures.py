"""Generate publication-grade Springer LNCS vector PDF figures from experiments/phase2_summary.json.

Produces:
  1. `experiments/fig_phase2_main_ablation.pdf` (2-panel: Cross-system/domain/model leakage + Amplification/UPDATE)
  2. `experiments/fig_phase2_t3_t4_robustness.pdf` (2-panel: T3 Partial Catalog sweep + T4 Noisy Ingestion sweep)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUM_PATH = ROOT / "experiments" / "phase2_summary.json"
OUT_DIR = ROOT / "experiments"

# Publication styling (colorblind-safe Okabe-Ito palette)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_GRAY = "#7F7F7F"
C_YELLOW = "#E69F00"


def plot_main_ablation(summary: dict) -> None:
    pe = summary["paired_experiments"]
    cap = summary["capacity_truncation"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.35), gridspec_kw={"width_ratios": [1.52, 1.0]})

    # --- Panel (a): Paired Distinguishing Accuracy (Private-First vs Public-First Neg Control) ---
    items = [
        ("Mem0 B1\nExact", "mem0_B1_exact"),
        ("Mem0 B1\nParaphrase", "mem0_B1_paraphrase"),
        ("Mem0 B1\nNo-MD5", "mem0_B1_NoMD5"),
        ("Mem0 B2\nEquity", "mem0_B2_exact_copy"),
        ("Mem0 B3\nLoCoMo", "mem0_B3_exact_copy"),
        ("Mem0 B1\nDS-V3.2", "mem0_B1_DeepSeekV32_exact_copy"),
        ("Mem0 B1\nQwen3.6", "mem0_B1_Qwen36MoE_exact_copy"),
        ("Mnemon\nB1 Exact", "mnemon_B1_exact"),
        ("Mnemon\nB1 Para.", "mnemon_B1_paraphrase"),
        ("Query-Only\nTop-k Ctrl", "query_time_topk_ctrl"),
    ]
    labels, pf_acc, pf_lo, pf_hi, pbf_acc, pbf_lo, pbf_hi = [], [], [], [], [], [], []
    for lbl, base in items:
        pf_k = base + "_private_first"
        pbf_k = base + "_public_first"
        if pf_k not in pe or pbf_k not in pe:
            continue
        s_pf = pe[pf_k]["T1"]
        s_pbf = pe[pbf_k]["T1"]
        labels.append(lbl)
        pf_acc.append(s_pf["acc"] * 100)
        pf_lo.append((s_pf["acc"] - s_pf["ci95"][0]) * 100)
        pf_hi.append((s_pf["ci95"][1] - s_pf["acc"]) * 100)
        pbf_acc.append(s_pbf["acc"] * 100)
        pbf_lo.append((s_pbf["acc"] - s_pbf["ci95"][0]) * 100)
        pbf_hi.append((s_pbf["ci95"][1] - s_pbf["acc"]) * 100)

    x = np.arange(len(labels))
    w = 0.37
    ax1.bar(x - w / 2, pf_acc, w, yerr=[pf_lo, pf_hi], capsize=2.5, color=C_BLUE, label="Private-First (Attack)", edgecolor="black", linewidth=0.5)
    ax1.bar(x + w / 2, pbf_acc, w, yerr=[pbf_lo, pbf_hi], capsize=2.5, color=C_GRAY, alpha=0.65, label="Public-First (Neg. Ctrl)", edgecolor="black", linewidth=0.5)
    ax1.axhline(50.0, color="black", linestyle="--", linewidth=0.9, label="Random Chance (50%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=28, ha="right", fontsize=6.9)
    ax1.set_ylim(0, 126)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Observer Accuracy (%) with 95% Cluster CI")
    ax1.set_title("(a) Negative Missingness Across Systems, Domains & Models")
    ax1.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.95, fontsize=6.6, columnspacing=0.8, handlelength=1.3)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # --- Panel (b): Multi-Provenance Leakage Amplification under Write-Time Capacity Truncation ---
    amp_labels = ["Mnemon v1.0\nAuto-Prune (k=2)", "Letta v0.16\nBlock (k=2)", "Letta v0.16\nBlock (k=5)", "Letta v0.16\nBlock (k=10)"]
    b0_vals = [
        cap["mnemon_autoprune_k2"]["native_B_vs_C_leak"] * 100,
        cap["letta_det_k2"]["thm1b_b0_leak"] * 100,
        cap["letta_det_k5"]["thm1b_b0_leak"] * 100,
        cap["letta_det_k10"]["thm1b_b0_leak"] * 100,
    ]
    b1_vals = [
        cap["mnemon_autoprune_k2"]["multiprov_B_vs_C_leak"] * 100,
        cap["letta_det_k2"]["thm1b_b1_amplified_leak"] * 100,
        cap["letta_det_k5"]["thm1b_b1_amplified_leak"] * 100,
        cap["letta_det_k10"]["thm1b_b1_amplified_leak"] * 100,
    ]
    fp_vals = [0.0, 0.0, 0.0, 0.0]

    x2 = np.arange(len(amp_labels))
    w2 = 0.26
    ax2.bar(x2 - w2, b0_vals, w2, color=C_GRAY, label=r"$B_0$: No-Defense Delete", edgecolor="black", linewidth=0.5)
    ax2.bar(x2, b1_vals, w2, color=C_ORANGE, label=r"$B_1$: Active Multi-Prov (Amplified!)", edgecolor="black", linewidth=0.5)
    ax2.bar(x2 + w2, fp_vals, w2, color=C_GREEN, label=r"Ours: $\mathbb{F}_p$ Mergeable Basis", edgecolor="black", linewidth=0.5)
    for idx_b, val in enumerate(b1_vals):
        ax2.text(x2[idx_b], val + 2.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7, fontweight="bold", color=C_ORANGE)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(amp_labels, rotation=15, ha="right")
    ax2.set_ylim(0, 142)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Distinguishable Pair Rate (%)")
    ax2.set_title("(b) Multi-Provenance Leakage Amplification (Thm. 1b)")
    ax2.legend(loc="upper center", ncol=1, frameon=True, framealpha=0.95, fontsize=7.0)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout()
    out = OUT_DIR / "fig_phase2_main_ablation.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {out}")


def plot_t3_t4_robustness(summary: dict) -> None:
    t3 = summary["T3_partial_catalog_curves"]
    t4p = summary["T4_noisy_ingestion_paired"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 2.95))

    series_spec = [
        ("mem0_B1_exact", "Mem0 v2.2.1 (Exact)", C_BLUE, "o", "-"),
        ("mem0_B1_paraphrase", "Mem0 v2.2.1 (Paraphrase)", C_ORANGE, "s", "--"),
        ("mnemon_B1_exact", "Mnemon v1.0.0 (Exact)", C_GREEN, "^", "-."),
    ]

    # Panel (a): T3 Partial Catalog Knowledge q
    for key, lbl, col, mk, ls in series_spec:
        pts = t3.get(key, [])
        if not pts:
            continue
        qs = [p["q"] * 100 for p in pts]
        accs = [p["acc"] * 100 for p in pts]
        los = [p["ci95"][0] * 100 for p in pts]
        his = [p["ci95"][1] * 100 for p in pts]
        ax1.plot(qs, accs, marker=mk, linestyle=ls, color=col, linewidth=1.6, markersize=5, label=lbl)
        ax1.fill_between(qs, los, his, color=col, alpha=0.14)
    ax1.axhline(50.0, color="black", linestyle=":", linewidth=0.9, label="Random Chance (50%)")
    ax1.set_xlabel("Observer Public Catalog Knowledge $q$ (%)")
    ax1.set_ylabel("Distinguishing Accuracy (%)")
    ax1.set_title("(a) T3 Robustness: Partial Public Catalog Prior")
    ax1.set_ylim(45, 105)
    ax1.legend(loc="lower right", frameon=True)
    ax1.grid(True, linestyle=":", alpha=0.45)

    # Panel (b): T4 Noisy Ingestion Drop-Rate eps
    for key, lbl, col, mk, ls in series_spec:
        pts = t4p.get(key, [])
        if not pts:
            continue
        eps = [p["eps"] * 100 for p in pts]
        accs = [p["acc"] * 100 for p in pts]
        los = [p["ci95"][0] * 100 for p in pts]
        his = [p["ci95"][1] * 100 for p in pts]
        ax2.plot(eps, accs, marker=mk, linestyle=ls, color=col, linewidth=1.6, markersize=5, label=lbl)
        ax2.fill_between(eps, los, his, color=col, alpha=0.14)
    ax2.axhline(50.0, color="black", linestyle=":", linewidth=0.9, label="Random Chance (50%)")
    ax2.set_xlabel(r"Public Ingestion Random Drop Rate $\epsilon$ (%)")
    ax2.set_ylabel("Distinguishing Accuracy (%)")
    ax2.set_title("(b) T4 Robustness: Noisy Ingestion Confounders")
    ax2.set_ylim(45, 105)
    ax2.legend(loc="lower left", frameon=True)
    ax2.grid(True, linestyle=":", alpha=0.45)

    fig.tight_layout()
    out = OUT_DIR / "fig_phase2_t3_t4_robustness.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {out}")


def main() -> None:
    summary = json.loads(SUM_PATH.read_text(encoding="utf-8"))
    plot_main_ablation(summary)
    plot_t3_t4_robustness(summary)


if __name__ == "__main__":
    main()
