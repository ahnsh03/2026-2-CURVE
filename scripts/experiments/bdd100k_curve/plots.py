"""Presentation figures from sealed predictions and measured counts."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from bddio import A, C, V, read, readrows, verify
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

INK = "#122731"
TEAL = "#00776F"
BLUE = "#3767AB"
GREY = "#647888"
SUB = "#455F6B"
LIGHT = "#D7E4E7"
AMBER = "#BF5314"
GP = "gp1400_s42"
PALETTE = [GREY, BLUE, AMBER, TEAL]
PINK = "#FF5666"
MINT = "#24EACA"
YELLOW = "#FFCB35"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": SUB,
        "xtick.color": SUB,
        "ytick.color": SUB,
        "axes.edgecolor": LIGHT,
        "font.size": 13,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def board(k, title, sub):
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    fig.text(
        0.055,
        0.931,
        f"CURVE    /    BDD100K VALIDATION                                      {k}",
        color=TEAL,
        fontsize=12,
        weight="bold",
    )
    fig.text(0.055, 0.847, title, size=28, weight="bold")
    fig.text(0.055, 0.793, sub, color=SUB, size=14)
    return fig


def finish(f, name, foot):
    f.add_artist(
        Line2D(
            [0.055, 0.945], [0.089, 0.089], lw=1, color=LIGHT, transform=f.transFigure
        )
    )
    f.text(0.055, 0.045, foot, size=11.4, color=SUB)
    f.savefig(V / (name + ".png"), dpi=160)
    f.savefig(V / (name + ".pdf"), dpi=150)
    plt.close(f)


def axes(f, pos):
    ax = f.add_axes(pos)
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.8, c=LIGHT)
    ax.tick_params(length=0, pad=8)
    ax.spines["left"].set_visible(False)
    return ax


def selection(t):
    by = {
        r["method"]: r for r in readrows(A / "bdd_methods.csv") if r["budget"] == "20"
    }
    k = int(by[GP]["k"])
    n = t["n"]
    exp = t["important"] / n
    vals = [
        exp,
        float(by["Entropy"]["precision"]),
        float(by[GP]["precision"]),
        float(by["Spatial"]["precision"]),
    ]
    hits = [
        k * exp,
        int(by["Entropy"]["hits"]),
        int(by[GP]["hits"]),
        int(by["Spatial"]["hits"]),
    ]
    text = ["Random (expected)", "Entropy", "IoU GP", "Spatial GP"]
    subtitle = f"Each method reviews {k:,} of {n:,} frames. The same spatial error rule is applied to every method."
    f = board(
        "01    /    SELECTION", "Lane errors found at a 20% review budget", subtitle
    )
    ax = axes(f, [0.235, 0.24, 0.66, 0.442])
    ax.grid(False)
    ax.grid(axis="x", lw=0.85, c=LIGHT)
    y = np.arange(4)[::-1]
    ax.barh(y, vals, color=PALETTE, height=0.48)
    ax.set_yticks(y, text, weight="bold", size=15)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.45, 3.45)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Share of reviewed frames with a confirmed error", labelpad=12)
    for j, (v, h) in enumerate(zip(vals, hits)):
        hs = f"{h:,.1f}" if j == 0 else f"{h:,}"
        ins = v > 0.42
        ax.text(
            v - 0.015 if ins else v + 0.015,
            3 - j,
            f"{v:.2%}   ·   {hs} / {k:,}",
            ha="right" if ins else "left",
            color="white" if ins else INK,
            va="center",
            size=14,
            weight="bold",
        )
    finish(
        f,
        "selection_efficiency",
        f"BDD100K val   /   {t['important']:,} frames meet the error rule. Random uses the population rate. Both GPs use 1,337 defined targets from 1,400 draws, seed 42.",
    )
    f = board("02    /    PRECISION", "Errors per 100 frames reviewed", subtitle)
    for j, (v, c) in enumerate(zip(vals, PALETTE)):
        a = f.add_axes([0.049 + 0.235 * j, 0.233, 0.196, 0.348])
        count = int(np.floor(100 * v + 0.5))
        a.set_xlim(-0.1, 10)
        a.set_ylim(-0.1, 10)
        a.set_axis_off()
        a.set_aspect("equal")
        for i in range(100):
            a.add_patch(
                Rectangle(
                    (i % 10, 9 - i // 10),
                    0.76,
                    0.76,
                    lw=0,
                    fc=c if i < count else "#E2EAEC",
                )
            )
        a.set_title(
            f"{text[j]}   ·   {count}", color=c, fontweight="bold", size=14, pad=15
        )
        a.text(
            0.5,
            -0.092,
            f"{hits[j]:,.1f} / {k:,}   ({v:.2%})"
            if j == 0
            else f"{hits[j]:,} / {k:,}   ({v:.2%})",
            transform=a.transAxes,
            color=SUB,
            ha="center",
        )
    finish(
        f,
        "precision_per_100",
        f"Counts per 100 are rounded. Random is the population rate ({t['important']:,}/{n:,}). Both GPs use 1,337 defined targets from 1,400 draws, seed 42.",
    )
    f = board(
        "03    /    LOW IoU",
        "Recovery of frames with lane IoU below 0.25",
        f"{t['low']:,} of {n:,} validation frames meet this separate whole-image condition.",
    )
    data = readrows(A / "bdd_methods.csv")
    ax = axes(f, [0.125, 0.228, 0.765, 0.456])
    for nm, label, c in zip(["Random", "Entropy", GP, "Spatial"], text, PALETTE):
        v = [r for r in data if r["method"] == nm]
        xs = [int(r["budget"]) for r in v]
        ys = (
            [x / 100 for x in xs]
            if nm == "Random"
            else [float(r["low_recall"]) for r in v]
        )
        ax.plot(xs, ys, "o-", linewidth=3, color=c, markersize=8, label=label)
        ax.annotate(
            f"{ys[-1]:.1%}",
            (20, ys[-1]),
            xytext=(12, {"Random": 2, "Entropy": -6, GP: -5, "Spatial": 5}[nm]),
            textcoords="offset points",
            va="center",
            color=c,
            weight="bold",
        )
    ax.set(xticks=[5, 10, 20], xlim=(4, 22.5), ylim=(0, 0.3))
    ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_xlabel("Fraction reviewed", labelpad=11)
    ax.set_ylabel("Low-IoU frames recovered", labelpad=14)
    ax.legend(frameon=False, ncol=4, bbox_to_anchor=(0.5, 1.16), loc="upper center")
    finish(
        f,
        "low_iou_recovery",
        "Secondary analysis   /   Empty prediction and empty annotation together have undefined IoU. All frames remain eligible for review.",
    )


def quality(t):
    data = readrows(A / "bdd_ledger.csv")
    x, y = [np.array([float(v[k]) for v in data]) for k in ("iou", "estimate")]
    f = board(
        "04    /    ESTIMATION",
        "Estimating lane quality before review",
        "Each bin groups frames with similar measured and predicted lane IoU. Darker bins contain more frames.",
    )
    ax = f.add_axes([0.105, 0.185, 0.305, 0.542])
    cm = LinearSegmentedColormap.from_list("bins", ["#C8E5E2", "#008981", "#073A42"])
    h = ax.hexbin(
        x,
        y,
        bins="log",
        gridsize=53,
        extent=(0, 1, 0, 1),
        mincnt=1,
        cmap=cm,
        linewidths=0.15,
        rasterized=True,
    )
    ax.plot([0, 1], [0, 1], "--", c=AMBER, lw=1.6)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_xlabel("Measured IoU", labelpad=6)
    ax.set_ylabel("GP estimate", labelpad=10)
    f.colorbar(h, cax=f.add_axes([0.43, 0.185, 0.011, 0.542])).set_label(
        "Frames per bin", labelpad=8
    )
    for i, (v, label, note) in enumerate(
        [
            (t["mae"], "Mean absolute error", "Absolute difference in IoU units"),
            (t["spearman"], "Spearman correlation", "Agreement in quality ranking"),
            (t["mean_iou"], "Mean lane IoU", "Measured on frames with a defined IoU"),
        ]
    ):
        y0 = 0.636 - i * 0.177
        f.text(0.555, y0, f"{v:.3f}", weight="bold", size=26, color=TEAL)
        f.text(0.683, y0 + 0.011, label, weight="bold", size=15)
        f.text(0.683, y0 - 0.034, note, size=11.5, color=SUB)
    finish(
        f,
        "quality_scatter",
        f"BDD100K val   /   IoU defined for {t['valid']:,} of {t['n']:,} images. The dashed diagonal indicates a perfect estimate. GP seed 42.",
    )
    agg = readrows(A / "bdd_aggregate.csv")
    f = board(
        "05    /    LABEL BUDGET",
        "How much labeled data does the GP need?",
        "The lane model stays fixed. Each point summarizes three training draws for the IoU GP.",
    )
    for j, (key, title, c) in enumerate(
        [
            ("mae", "IoU prediction error (MAE)", BLUE),
            ("low_recall", "Low-IoU recall at 20% review", TEAL),
        ]
    ):
        ax = axes(f, [0.103 + 0.46 * j, 0.224, 0.355, 0.432])
        u = np.array([int(v["labels"]) for v in agg])
        a = np.array([float(v[key]) for v in agg])
        b = np.array([float(v[key + "_std"]) for v in agg])
        ax.errorbar(
            range(len(a)),
            a,
            yerr=b,
            c=c,
            elinewidth=2,
            capsize=6,
            lw=3,
            marker="o",
            ms=9,
        )
        ax.set_title(title, weight="bold", color=INK, pad=23, size=16)
        ax.set_xticks(range(len(a)), [f"{v:,}" for v in u], size=12)
        ax.set_xlabel("Labels drawn for GP training", labelpad=12)
        ax.set_xlim(-0.3, len(a) - 0.65)
        if j:
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
            ax.set_ylim(0.18, 0.27)
            ax.axhline(0.2, lw=1.4, c=GREY, ls="--")
            ax.text(
                5.12, 0.201, "Random", ha="right", va="bottom", fontsize=10, color=GREY
            )
        else:
            ax.set_ylim(0, (a + b).max() * 1.32)
        for k, v in enumerate(a):
            ax.annotate(
                f"{v:.1%}" if j else f"{v:.3f}",
                (k, v + b[k]),
                xytext=(0, 11),
                textcoords="offset points",
                ha="center",
                size=11,
                color=c,
            )
    finish(
        f,
        "sample_efficiency",
        f"Bars show one sample standard deviation across GP seeds. Low IoU means IoU < 0.25 ({t['low']:,} frames). The perception model used 20,000 training images.",
    )


def reports():
    verify(C / "bdd_evaluated.done")
    t = read(A / "bdd_summary.json")
    selection(t)
    quality(t)


if __name__ == "__main__":
    reports()
