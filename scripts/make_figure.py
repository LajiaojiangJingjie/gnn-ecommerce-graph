"""Render assets/results.png from the numbers reported in README.md.

Run from the repository root:  python scripts/make_figure.py
Values are copied from logs/node_classification.log and logs/link_prediction.log
(CPU run on 2026-12-10, seed 0).
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "results.png"

# ---- numbers (see logs/*.log) -------------------------------------------------
NC_MODELS = ["MLP\n(no graph)", "GCN", "GraphSAGE", "MPNN\n(ours)"]
NC_ACC = [0.8117, 0.8995, 0.9009, 0.9017]
NC_F1 = [0.7411, 0.8849, 0.8876, 0.8934]

LP_METHODS = ["Common\nneighbour", "MLP\n(no graph)", "MPNN\n+ dot", "MPNN\n+ edge-msg"]
LP_RAND = [0.9617, 0.7557, 0.9213, 0.9106]
LP_HARD = [0.7196, 0.6678, 0.7190, 0.7325]

C_ACC = "#4C72B0"
C_F1 = "#DD8452"
C_RAND = "#55A868"
C_HARD = "#C44E52"


def grouped(ax, labels, series, colors, title, ylabel, ylim, legend):
    x = np.arange(len(labels))
    width = 0.36
    for i, (vals, color) in enumerate(zip(series, colors)):
        offset = (i - (len(series) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=legend[i], color=color,
                      edgecolor="white", linewidth=0.8, zorder=3)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10.5, pad=8)
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(fontsize=8.5, frameon=True, framealpha=0.95, edgecolor="#DDDDDD",
              loc="upper center", ncol=2)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=160)

    grouped(axes[0], NC_MODELS, [NC_ACC, NC_F1], [C_ACC, C_F1],
            "Node classification (10 classes, test split)",
            "score", (0.50, 1.02), ["Accuracy", "Macro-F1"])

    grouped(axes[1], LP_METHODS, [LP_RAND, LP_HARD], [C_RAND, C_HARD],
            "Link prediction (test split)",
            "AUC", (0.55, 1.16), ["random negatives", "2-hop hard negatives"])

    fig.suptitle("Amazon Computers co-purchase graph - edge-message MPNN vs baselines",
                 fontsize=11.5, y=0.99)
    fig.text(0.01, 0.015,
             "Both y-axes start above 0.50.  Node classification: Macro-F1 minus Accuracy gap "
             "shrinks from 7.06 pts (MLP) to 0.83 pts (ours) - the gain is on rare classes.  "
             "Link prediction: under random negatives the\nzero-training common-neighbour "
             "heuristic is saturated (0.962); under 2-hop hard negatives every method drops "
             "below 0.74 and the GNN overtakes it (0.733 vs 0.720).",
             fontsize=7.2, color="#555555", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
