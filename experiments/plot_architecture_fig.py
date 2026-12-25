"""Generate publication-grade vector PDF architecture diagram: paper/figs/fig_architecture.pdf."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "paper" / "figs" / "fig_architecture.pdf"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
})


def box(ax, x, y, w, h, text, fc, ec="#222222", lw=1.0, bold=False, fs=7.5, tc="#111111"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fs,
        fontweight="bold" if bold else "normal", color=tc,
        linespacing=1.22,
    )


def arrow(ax, x1, y1, x2, y2, color="#333333", lw=1.2, ls="-", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)


def main() -> None:
    fig, ax = plt.subplots(figsize=(8.8, 3.15))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Background bands: Top = Attack/Problem, Bottom = Dual-Layer Defense (TCB)
    top_bg = FancyBboxPatch(
        (0.008, 0.56), 0.984, 0.41,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        facecolor="#FFF5F0", edgecolor="#D55E00", linewidth=0.9, linestyle="--",
    )
    ax.add_patch(top_bg)
    ax.text(0.02, 0.945, "(a) Undefended Shared Agent Memory: Write-Time Suppression Causes Post-Revocation Negative Missingness",
            fontsize=8.2, fontweight="bold", color="#A63603", va="top")

    bot_bg = FancyBboxPatch(
        (0.008, 0.02), 0.984, 0.50,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        facecolor="#F2FAF6", edgecolor="#009E73", linewidth=0.9, linestyle="-",
    )
    ax.add_patch(bot_bg)
    ax.text(0.02, 0.495, "(b) Our Dual-Layer Bounded-Revocation Defense (TCB-Isolated Recovery Before Raw Log Expiry)",
            fontsize=8.2, fontweight="bold", color="#006D50", va="top")

    # --- Top Row (Undefended Pipeline) ---
    box(ax, 0.022, 0.62, 0.165, 0.25,
        "Multi-Source Stream\n1. Private ($s_P$): CVE-A\n2. Public ($s_U$): CVE-A, B",
        fc="#FFFFFF", ec="#555555", fs=7.1)
    box(ax, 0.225, 0.61, 0.225, 0.27,
        "Write-Time Suppression\n- NOOP / Semantic Skip\n- LLM UPDATE Taint\n- Capacity Truncation ($k$)",
        fc="#FDE0DD", ec="#D55E00", lw=1.1, bold=False, fs=7.0)
    box(ax, 0.490, 0.62, 0.185, 0.25,
        "Raw Log Expires\n+ Revoke $s_P$\n(Even Perfect PRR = 0\nLinEra / Delete)",
        fc="#FFFFFF", ec="#555555", fs=7.0)
    box(ax, 0.715, 0.61, 0.260, 0.27,
        "Post-Revocation Leak!\nPublic CVE-A Missing (or\n$B_1$ Amplified Eviction)\n$\\rightarrow$ 93.8%-100% T1/T2 Acc",
        fc="#FCBBA1", ec="#A63603", lw=1.2, bold=True, fs=7.1, tc="#67000D")

    arrow(ax, 0.189, 0.745, 0.223, 0.745, color="#A63603")
    arrow(ax, 0.452, 0.745, 0.488, 0.745, color="#A63603")
    arrow(ax, 0.677, 0.745, 0.713, 0.745, color="#A63603")

    # --- Bottom Row (Our Dual-Layer Defense) ---
    box(ax, 0.022, 0.12, 0.175, 0.28,
        "Stateless Pre-Dedup\nInterceptor (Prop. 2)\nExtract $(s, t, \\pi, v)$\nBEFORE LLM/Trunc.",
        fc="#E8F4FA", ec="#0072B2", lw=1.1, fs=7.0)

    # Layer 1 (upper sub-track)
    box(ax, 0.245, 0.285, 0.305, 0.160,
        "Layer 1: Untainted Evidence Shadow\nNo Truncation (Mem0 / Mnemon default)\n$\\leq b+1$ clean sources/key, $O(T(b+1))$",
        fc="#FFFFFF", ec="#0072B2", lw=1.0, fs=6.9)
    # Layer 2 (lower sub-track)
    box(ax, 0.245, 0.058, 0.305, 0.175,
        "Layer 2: C++17 Mergeable $\\mathbb{F}_p$ Basis\nTruncated (Mnemon prune / Letta Block)\n$\\leq 2k(b+1)$ recs ($p_{61}/p_{127}$), Zero $O(M+T)$ dict",
        fc="#FFFFFF", ec="#009E73", lw=1.1, fs=6.9)

    box(ax, 0.595, 0.12, 0.155, 0.28,
        "Revoke $D$ ($|D|\\leq b$)\nPurge $D$ & Taint\nRebuild Exact\n$V_k(H \\setminus D)$",
        fc="#E8F4FA", ec="#0072B2", lw=1.1, fs=7.0)

    box(ax, 0.788, 0.11, 0.190, 0.30,
        "Counterfactual View\nRER = 100%, PRR = 0\nAdv(BR-HI) = 0\n(T1-T4 Acc $\\approx$ 50%)",
        fc="#C7EAE5", ec="#006D50", lw=1.2, bold=True, fs=7.1, tc="#00441B")

    # Arrows connecting Bottom Row
    arrow(ax, 0.199, 0.31, 0.243, 0.355, color="#0072B2")
    arrow(ax, 0.199, 0.21, 0.243, 0.155, color="#009E73")
    arrow(ax, 0.552, 0.355, 0.593, 0.30, color="#0072B2")
    arrow(ax, 0.552, 0.155, 0.593, 0.21, color="#009E73")
    arrow(ax, 0.752, 0.26, 0.786, 0.26, color="#006D50", lw=1.4)

    fig.tight_layout(pad=0.2)
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {OUT_PDF}")


if __name__ == "__main__":
    main()
