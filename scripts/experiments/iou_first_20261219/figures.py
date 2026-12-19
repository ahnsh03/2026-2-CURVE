"""Publication-independent figures from the sealed experiment tables."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK = "#152E43"
GREY = "#697D8E"
TEAL = "#007C75"
BLUE = "#345DAC"
AMBER = "#B4531C"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelcolor": INK,
        "ytick.color": INK,
        "xtick.color": GREY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
    }
)


def table(root, name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def style(ax):
    ax.tick_params(length=0, pad=6)
    ax.grid(axis="x", color="#DBE4EB", lw=0.8)


def summary(root, perf):
    models = [
        ("old28", "Original 28"),
        ("append", "Extended 35"),
        ("single", "Previous 20"),
        ("with_NF", "22 · 20 + N,F"),
        ("multi", "Prior 29 · 3 passes"),
        ("cv_first", "24 · default GP"),
        ("hp2_policy", "24 · tuned + policy"),
        ("stage1", "29 · default GP"),
        ("stage2", "29 · tuned GP"),
        ("stage3", "29 · combined"),
        ("iou_only", "29 · IoU only"),
        ("threshold", "29 · thresholds only"),
    ]
    shades = [GREY] * 5 + [BLUE] * 2 + [TEAL] * 3 + [AMBER] * 2
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 6.6))
    fig.subplots_adjust(left=0.208, right=0.97, bottom=0.15, top=0.78, wspace=0.15)
    fig.text(0.035, 0.925, "Estimating IoU and ranking reviews", weight="bold", fontsize=17)
    fig.text(
        0.035, 0.865, "R1–R3  /  45,000 frames  /  44,189 defined IoUs  /  9,000 reviews", color=GREY
    )
    y = np.arange(len(models))
    for i, (field, title) in enumerate(
        [("mae", "IoU MAE   ↓"), ("found", "Critical frames found   ↑")]
    ):
        a = ax[i]
        vals = np.array([float(perf["CUM", k][field]) for k, _ in models])
        a.barh(y, vals, color=shades, height=0.61)
        a.set_yticks(y, [s if not i else "" for k, s in models])
        a.invert_yaxis()
        a.set_xlim(0, max(vals) * 1.22)
        a.set_title(title, loc="left", fontsize=12, pad=11)
        style(a)
        for j, v in enumerate(vals):
            a.text(
                v + max(vals) * 0.02,
                j,
                f"{v:.5f}" if i == 0 else f"{v:,.0f}",
                va="center",
                fontsize=9.4,
            )
    fig.text(
        0.035,
        0.035,
        "The new 29-input model uses two perception passes. The last four rows share all GP predictions.",
        color=GREY,
        fontsize=9,
    )
    fig.savefig(root / "stages.png", dpi=170)
    plt.close(fig)


def transfer(root, perf):
    prefs = [
        ("with_NF", "22 · 1 pass", GREY),
        ("multi", "Prior 29 · 3 passes", BLUE),
        ("threshold", "29 · thresholds only", AMBER),
        ("stage3", "29 · combined", TEAL),
    ]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.8))
    fig.subplots_adjust(left=0.09, right=0.95, bottom=0.23, top=0.76, wspace=0.29)
    fig.text(0.04, 0.922, "Review budget and transfer to other roads", fontsize=16, weight="bold")
    fig.text(
        0.04,
        0.85,
        "All rankings were frozen before scoring. The two new 29-input policies share identical IoU predictions.",
        color=GREY,
    )
    budgets = table(root, "budgets")
    a = ax[0]
    for k, label, color in prefs:
        data = [r for r in budgets if r["panel"] == "CUM" and r["model"] == k]
        a.plot(
            [int(r["pct"]) for r in data],
            [int(r["found"]) for r in data],
            color=color,
            lw=2,
            marker="o",
            ms=5,
            label=label,
        )
    a.set_xticks([5, 10, 15, 20], ["5%", "10%", "15%", "20%"])
    a.grid(axis="y", color="#DBE4EB")
    a.tick_params(length=0)
    a.set_title("Critical frames found · R1–R3", loc="left", pad=12, fontsize=12)
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.04),
    )
    a = ax[1]
    labels = [("CUM", "R1–R3"), ("TN", "Twilight / night"), ("FIXED", "Fixed roads")]
    y = np.arange(3)
    for j, (k, label, color) in enumerate([prefs[i] for i in (0, 1, 3)]):
        vals = [float(perf[p, k]["mae"]) for p, _ in labels]
        a.barh(y + (j - 1) * 0.23, vals, height=0.19, color=color)
        for x, v in zip(y, vals):
            a.text(v + 0.001, x + (j - 1) * 0.23, f"{v:.4f}", fontsize=8.7, va="center")
    a.set_xlim(0, a.get_xlim()[1] * 1.16)
    a.set_yticks(y, [label for _, label in labels])
    a.invert_yaxis()
    a.set_title("IoU MAE by evaluation set   ↓", loc="left", pad=12, fontsize=12)
    style(a)
    fig.savefig(root / "transfer.png", dpi=170)
    plt.close(fig)


def ablation(root):
    rows = sorted(
        [r for r in table(root, "ablation") if r["change"].startswith("remove_")],
        key=lambda r: float(r["delta_mae"]),
    )
    labels = dict(
        L="Image tone & texture",
        A="Near / far size",
        S="Near / far soft overlap",
        H="High / low confidence",
        P="RGB support",
        U="Uncovered highlights",
        LR="Left / right size",
        Y="Upper / lower size",
        sky="Outside lane ROI",
        NF="N and F",
        vertQ="Vertical soft overlap",
        stop="Stop line size",
        shape="Thickness & borders",
        lightY="Brightness response",
    )
    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    fig.subplots_adjust(left=0.29, right=0.935, top=0.83, bottom=0.12)
    fig.text(0.04, 0.92, "Effect of removing one feature group", fontsize=16, weight="bold")
    fig.text(
        0.04,
        0.865,
        "Development folds only  /  29 inputs  /  positive values indicate higher error after removal",
        color=GREY,
    )
    vals = np.array([float(r["delta_mae"]) for r in rows])
    y = np.arange(len(vals))
    ax.barh(y, vals, height=0.64, color=[TEAL if v >= 0 else AMBER for v in vals])
    ax.set_yticks(y, [labels[r["change"][7:]] for r in rows])
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("Change in weighted IoU MAE")
    style(ax)
    fig.savefig(root / "ablation.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    dst = Path(sys.argv[1])
    scores = {(r["panel"], r["model"]): r for r in table(dst, "performance")}
    summary(dst, scores)
    transfer(dst, scores)
    ablation(dst)
