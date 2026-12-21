"""Summarize two different objectives on the second fresh cohort."""

import numpy as np
from bddio import B, C, R, check, readrows, rows, verify
from evaluate import bootstrap
from plots import BLUE, GREY, INK, TEAL, axes, board, finish


def run():
    verify(C / "grid_evaluated.done")
    path = R / "10_grid"
    results = readrows(path / "comparison.csv")
    diag = []
    for split in ("gridtest", "val"):
        f = readrows(path / (split + "_ledger.csv"))
        y = np.array([int(r["event"] == "True") for r in f], np.int64)
        # The bootstrap function uses the key Entropy to identify its paired
        # reference. Relabel both references explicitly in the exported table.
        ref = "global11_spatial_42"
        for tag in ("Entropy", ref):
            ranks = {"Entropy": np.argsort([int(r["rank_" + tag]) for r in f])}
            for key in ("grid55_spatial_42", "pca23_spatial_42"):
                ranks[key] = np.argsort([int(r["rank_" + key]) for r in f])
            for rec in bootstrap(y, ranks):
                if rec["reference"] == "Entropy":
                    rec["reference"] = tag
                    diag.append(dict(split=split, **rec))
    rows(B / "grid_spatial_intervals.csv", diag)
    a, b, c = [r for r in results if r["split"] == "gridtest"]
    check(a["branch"] == "global11" and b["branch"] == "grid55", "report ordering")
    n, k = int(a["n"]), int(a["k"])
    f = board(
        "13    /    REVIEW TARGETS",
        "What should a reviewer look for?",
        f"The same {n:,} unseen images, the same lane model and a budget of {k:,} reviews. Each panel uses a different definition of an error.",
    )
    for j in range(2):
        ax = axes(f, [0.165 + j * 0.425, 0.241, 0.326, 0.404])
        cnt = int(a["low" if j == 0 else "important"])
        ttl = ["Low lane IoU", "Regional errors"][j]
        ax.set_title(ttl, weight="bold", size=16, pad=21, color=INK)
        vals = [
            cnt * k / n,
            int(a["entropy_low_hits" if j == 0 else "entropy_hits"]),
        ] + [float(x["low_hits" if j == 0 else "spatial_hits"]) for x in [a, b, c]]
        ax.grid(False)
        ax.grid(axis="x", color="#DBE3E5")
        for i, (v, col) in enumerate(zip(vals, [GREY, BLUE, TEAL, TEAL, TEAL])):
            ax.barh(4 - i, v, height=0.55, color=col)
            ax.text(
                v - 19 if v > 380 else v + 16,
                4 - i,
                f"{v:.1f}" if i == 0 or (i > 1 and not j) else f"{v:.0f}",
                ha="right" if v > 380 else "left",
                va="center",
                weight="bold",
                c="white" if v > 380 else INK,
                size=13,
            )
        ax.set_xlim(0, k)
        ax.set_xticks(np.linspace(0, k, 5))
        ax.set_yticks(
            range(4, -1, -1),
            ["Random*", "Entropy", "GP · 11", "GP · 55", "GP · 23"]
            if j == 0
            else ["Random*", "Entropy", "GP · 11", "GP · 55", "GP · 23"],
        )
        ax.set_xlabel(f"Found out of {cnt:,} qualifying frames", labelpad=11)
    f.text(
        0.055,
        0.735,
        "Left    IoU GP ranks frames by estimated quality, averaged over three draws.    Right    Spatial GP ranks regional errors, seed 42.",
        size=12.3,
        color=INK,
    )
    finish(
        f,
        "review_targets",
        "*Random is the exact expectation.    11 = whole image    /    55 = whole image and eight regions    /    23 = whole image and 12 local PCs.    Low IoU is below 0.25.",
    )


if __name__ == "__main__":
    run()
