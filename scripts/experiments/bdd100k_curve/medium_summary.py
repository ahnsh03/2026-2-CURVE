"""Chart the preset review result and GP calibration on the same held-out IDs."""

import matplotlib
import numpy as np
from bddio import check, readrows, rows, verify
from medium_plan import MODELS, SEEDS, U
from medium_rank import overlap

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    verify(U / "verify.done")
    records = readrows(U / "comparison.csv")
    iou = {
        r["detector"]: float(r["batch16"])
        for r in readrows(U / "detection.csv")
        if r["gt"] == "linear"
    }

    def metric(m, split, method, key):
        return float(
            next(
                r[key]
                for r in records
                if r["scope"] == "all"
                and r["detector"] == m
                and r["split"] == split
                and r["method"] == method
            )
        )

    with np.load(U / "truth.npz") as f:
        data = dict(f)
    overlap_rows = []
    for m in MODELS:
        t = data[m]
        with np.load(U / f"train_{m}_scores.npz") as f:
            np.testing.assert_array_equal(f["ids"], data["ids"])
            c = f["rank_confidence"] <= 2000
            for s in SEEDS:
                g = f[f"rank_gp_{s}"] <= 2000
                empty = t.sum(1) == 0
                overlap_rows.append(
                    dict(
                        model=m,
                        seed=s,
                        budget=2000,
                        common=int((c & g).sum()),
                        common_fraction=(c & g).mean() * 5,
                        empty_both=int(empty.sum()),
                        empty_in_gp=int((empty & g).sum()),
                        empty_in_confidence=int((empty & c).sum()),
                    )
                )
    rows(U / "review_overlap.csv", overlap_rows)
    navy, gray, teal, rust = "#182b44", "#63758b", "#007d73", "#b85227"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": navy,
            "axes.labelcolor": gray,
            "xtick.color": gray,
            "ytick.color": gray,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#bfcbd4",
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(12.4, 5.85), gridspec_kw={"width_ratios": [1.14, 1]}
    )
    fig.subplots_adjust(left=0.069, right=0.967, top=0.665, bottom=0.20, wspace=0.28)
    fig.text(
        0.04, 0.914, "BDD100K    /    TwinLiteNet+ Medium", fontsize=18, weight="bold"
    )
    fig.text(
        0.04,
        0.861,
        f"Lane IoU by the authors’ batch metric     •     BDD-B0  {iou['b0']:.2%}     /     Public Medium  {iou['public']:.2%}",
        fontsize=11,
        color=gray,
    )
    a, b = axes
    for ax, title, sub in [
        (
            a,
            "Low-IoU frames among reviewed images",
            "2,000 of 10,000 validation images per detector",
        ),
        (b, "GP calibration on Public Medium", "Same 8,000 images for both GP fits"),
    ]:
        ax.text(0, 1.22, title, transform=ax.transAxes, fontsize=13, weight="bold")
        ax.text(0, 1.115, sub, transform=ax.transAxes, color=gray)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3e9ec")
        ax.tick_params(length=0, pad=7)
    for j, (key, name, col) in enumerate(
        [
            ("random", "Random (expected)", "#b7c5cf"),
            ("confidence", "Confidence", navy),
            ("gp", "11-feature GP", teal),
        ]
    ):
        values = [100 * metric(m, "full", key, "precision") for m in MODELS]
        bars = a.bar(
            np.arange(2) + (j - 1) * 0.25, values, width=0.212, color=col, label=name
        )
        a.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=9)
    a.set_xticks([0, 1], ["BDD-B0", "Public Medium"])
    a.set_ylim(0, 100)
    a.set_yticks(range(0, 101, 20), [f"{x}%" for x in range(0, 101, 20)])
    a.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.30),
        ncol=3,
        frameon=False,
        fontsize=9,
        handlelength=1.1,
        columnspacing=1.5,
    )
    pick = np.flatnonzero([r["role"] == "eval" for r in readrows(U / "partition.csv")])
    y = overlap(data["public"])[pick]
    b.plot([0, 0.7], [0, 0.7], ls="--", color="#9eaab5", lw=1.4)
    bins = []
    for k, label, split, col in [
        ("train", "Train-fitted GP", "train8k", rust),
        ("cal", "Val-calibrated GP", "cal8k", teal),
    ]:
        with np.load(U / f"{k}_public_scores.npz") as f:
            ix = pick if k == "train" else np.arange(len(pick))
            np.testing.assert_array_equal(data["ids"][pick], f["ids"][ix])
            score = np.concatenate([f[f"gp_{s}"][ix] for s in SEEDS])
        t = np.tile(y, len(SEEDS))
        valid = np.flatnonzero(np.isfinite(t))
        bins_ix = np.array_split(valid[np.argsort(score[valid])], 10)
        xx = [score[g].mean() for g in bins_ix]
        yy = [t[g].mean() for g in bins_ix]
        for i, g in enumerate(bins_ix):
            bins.append(
                dict(
                    fit=k,
                    decile=i + 1,
                    scored_image_seed_pairs=len(g),
                    estimated=xx[i],
                    actual=yy[i],
                )
            )
        check(max(xx + yy) < 0.7, "axis overflow")
        b.plot(
            xx,
            yy,
            "o-",
            lw=2,
            ms=5,
            color=col,
            label=f"{label}   MAE {metric('public', split, 'gp', 'mae'):.4f}",
        )
    b.set(
        xlim=(0, 0.7), ylim=(0, 0.7), xlabel="GP estimate", ylabel="Measured lane IoU"
    )
    b.legend(loc="upper left", frameon=False, fontsize=9)
    rows(U / "calibration.csv", bins)
    fig.text(
        0.04,
        0.02,
        "Low IoU < 0.25. Three GP fit seeds. Each point groups one tenth of valid estimates. The dashed line marks perfect calibration.",
        fontsize=9,
        color=gray,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(U / f"medium_comparison.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
