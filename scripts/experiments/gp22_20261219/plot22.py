"""Plot CUM errors and changes at fixed review budgets using only the report tables."""

import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def records(folder, name):
    with (folder / name).open() as file:
        return [row for row in csv.DictReader(file) if row["panel"] == "CUM"]


def plot(folder):
    perf = {r["model"]: r for r in records(folder, "performance.csv")}
    hits = {(r["model"], int(r["pct"])): int(r["hits"]) for r in records(folder, "budgets.csv")}
    colors = ("#46556a", "#b85b19", "#007e71", "#5356b4")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.3, 5.05))
    fig.subplots_adjust(left=0.07, right=0.977, top=0.76, bottom=0.22, wspace=0.25)
    fig.text(
        0.067,
        0.92,
        "CURVE   /   22 inputs, 45,000 candidate frames",
        fontsize=17,
        weight="bold",
        color="#192937",
    )
    for a in (ax, bx):
        a.spines[["top", "right", "left"]].set_visible(False)
        a.spines["bottom"].set_color("#bcc4ce")
        a.tick_params(length=0, pad=6, colors="#374251")
        a.grid(axis="y", color="#e0e6ec", linewidth=0.7)
        a.set_axisbelow(True)
    ax.set_title("IoU mean absolute error   /   lower is better", loc="left", pad=14, fontsize=12)
    for j, (profile, name) in enumerate(
        [("base", "1,400 baseline"), ("match_random", "1,912 random"), ("selected", "1,912 targeted")]
    ):
        d = perf[profile + "__original"]
        v = [float(d[k]) for k in ("mae", "under25_mae", "rest_mae")]
        p = ax.bar(np.arange(3) + (j - 1) * 0.29, v, 0.27, label=name, color=colors[j])
        ax.bar_label(p, fmt="%.3f", padding=3, fontsize=8)
    ax.set_xticks([0, 1, 2], ["All defined\n44,189", "IoU < 0.25\n2,819", "IoU ≥ 0.25\n41,370"])
    ax.set_ylim(0, 0.25)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.155),
        ncol=3,
        frameon=False,
        fontsize=9,
        handlelength=1.2,
    )
    bx.set_title(
        "Additional critical frames found vs 1,400 + original", loc="left", pad=14, fontsize=12
    )
    x = [5, 10, 15, 20]
    bx.axhline(0, color=colors[0], linewidth=1, linestyle="--")
    for key, label, color, m in [
        ("base__gate", "1,400 + gate", colors[0], "o"),
        ("selected__optimized", "1,912 + rank", colors[2], "s"),
        ("selected__gate", "1,912 + gate", colors[3], "^"),
    ]:
        delta = [hits[key, p] - hits["base__original", p] for p in x]
        bx.plot(x, delta, marker=m, markersize=6, linewidth=2, color=color, label=label)
        bx.text(
            20.6,
            delta[-1] + (12 if m == "^" else -8),
            f"{delta[-1]:+d}",
            color=color,
            va="center",
            fontsize=10,
        )
    bx.set_xticks(x, [str(p) + "%" for p in x])
    bx.set_xlim(4, 23.5)
    bx.set_ylim(-410, 500)
    bx.set_xlabel("Share reviewed per round", fontsize=10, color="#374251")
    bx.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.155),
        ncol=3,
        frameon=False,
        fontsize=9,
        handlelength=1.2,
    )
    with (folder / "gp22.png").open("xb") as stream:
        fig.savefig(stream, format="png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
