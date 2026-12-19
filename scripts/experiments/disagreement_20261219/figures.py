"""Descriptive plots and verified 30 m examples from the frozen candidate inputs."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np

from archive import PARENTS
from evaluate import FIELDS, HH, write_csv
from study import CASE_NAMES, VARIANTS

DARK = "#193247"
TEAL = "#00897d"
RED = "#cc492c"
GRAY = "#b4c3d1"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRAY,
        "axes.labelcolor": DARK,
        "text.color": DARK,
        "xtick.color": DARK,
        "ytick.color": DARK,
        "axes.titleweight": "bold",
    }
)


def rows(report, name):
    with (report / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def save(fig, report, name):
    path = report / (name + ".png")
    with path.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=150, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def scatter(report, rounds):
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 10.8))
    fig.subplots_adjust(hspace=0.46, wspace=0.28, top=0.89, bottom=0.13)
    fig.suptitle(
        "Lane and drivable area disagreement across 45,000 candidates",
        x=0.08,
        y=0.987,
        ha="left",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.08,
        0.95,
        "Values in % of ROI area  /  asinh axes to include zeros  /  "
        "IoU panels omit empty unions  /  dashed lines mark fit quartiles (Q3)",
        size=11,
    )
    for i, ((d, res), cut) in enumerate(zip(rounds, rows(report, "cutoffs"))):
        for j, (x, y) in enumerate([("N", "F"), ("N", "F"), ("M", "D")]):
            ax = axes[i, j]
            a, b = 100 * d[x], 100 * d[y]
            for axis in (ax.set_xscale, ax.set_yscale):
                axis("asinh", linear_width=0.025)
            if j == 1:
                for flag, color in [(False, GRAY), (True, RED)]:
                    mask = d["critical"] == flag
                    ax.scatter(a[mask], b[mask], c=color, alpha=0.40, s=4, edgecolors="none")
                miss = (d["case"] == HH) & d["critical"] & ~res["auto", "G1-1"]["selected"]
                ax.scatter(a[miss], b[miss], s=42, facecolors="none", edgecolors=DARK, linewidths=1)
            else:
                good = np.isfinite(d["iou"])
                point = ax.scatter(
                    a[good],
                    b[good],
                    c=d["iou"][good],
                    s=4,
                    alpha=0.75,
                    vmin=0,
                    vmax=1,
                    cmap="viridis",
                    edgecolors="none",
                )
            if x == "N":
                ax.axvline(100 * float(cut["n75"]), color=DARK, ls="--", lw=0.8)
                ax.axhline(100 * float(cut["f75"]), color=DARK, ls="--", lw=0.8)
            else:
                ax.axhline(0, color=DARK, lw=0.8)
            for axis in (ax.xaxis, ax.yaxis):
                lo, hi = axis.get_view_interval()
                ticks = [-10, -1, -0.1, -0.025, 0, 0.025, 0.1, 1, 10]
                axis.set_major_locator(
                    matplotlib.ticker.FixedLocator([t for t in ticks if lo <= t <= hi])
                )
                axis.set_minor_locator(matplotlib.ticker.NullLocator())
                axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda z, _: f"{z:g}"))
            ax.set_xlabel(x + " (%)")
            ax.set_ylabel(y + " (%)")
            ax.set_title(
                f"R{i + 1}  /  {PARENTS[i]}     " + ("Critical errors" if j == 1 else "Lane IoU"),
                loc="left",
            )
    fig.colorbar(
        point,
        cax=fig.add_axes([0.08, 0.037, 0.25, 0.014]),
        orientation="horizontal",
        label="30 m lane IoU",
    )
    fig.legend(
        handles=[
            Line2D([], [], marker="o", color=c, ls="", label=lab, mfc=fill)
            for c, lab, fill in [
                (GRAY, "Other", GRAY),
                (RED, "Critical error", RED),
                (DARK, "High N and F, small |D|, missed by 28", "none"),
            ]
        ],
        loc="lower right",
        bbox_to_anchor=(0.93, 0.018),
        ncol=3,
        frameon=False,
    )
    save(fig, report, "scatter")


def deciles(report):
    records = rows(report, "deciles")
    fig, axes = plt.subplots(3, 4, figsize=(13.5, 8), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.4, wspace=0.14, top=0.84, bottom=0.12)
    fig.suptitle(
        "How often do errors occur at each disagreement level?",
        x=0.095,
        ha="left",
        weight="bold",
        fontsize=18,
    )
    fig.text(
        0.095,
        0.91,
        "Bins use each parent's fit deciles. Ties stay together in the lower bin. "
        "Gaps indicate no candidates.",
        size=11,
    )
    for i in range(3):
        for j, f in enumerate(FIELDS):
            ax = axes[i, j]
            points = [
                r
                for r in records
                if r["round"] == str(i + 1) and r["split"] == "eval" and r["field"] == f
            ]
            x = np.arange(1, 11)
            freq = [int(r["n"]) / 150 for r in points]
            err = [100 * float(r["critical_rate"] or "nan") for r in points]
            ax.bar(x, freq, color="#91cfc5", width=0.8, label="Candidate share")
            ax.plot(x, err, color=RED, marker="o", markersize=4, label="Critical error rate")
            ax.set(ylim=(0, 100), xticks=[1, 3, 5, 7, 9], yticks=[0, 25, 50, 75, 100])
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e5ebf0")
            ax.set_title(f"R{i + 1}   {f}", loc="left")
            if j == 0:
                ax.set_ylabel("Percent")
            if i == 2:
                ax.set_xlabel("Fit decile")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.92, 0.904),
        ncol=2,
    )
    save(fig, report, "deciles")


def comparison(report):
    records = rows(report, "rounds") + rows(report, "summary")
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 5.1), sharey=True)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.78, bottom=0.14, wspace=0.18)
    fig.suptitle(
        "Critical errors found at a fixed review budget", x=0.055, ha="left", fontsize=18, weight="bold"
    )
    fig.text(
        0.055,
        0.865,
        "Change from the archived 28-feature selection. Each round reviews 3,000 of 15,000 candidates.",
    )
    labels = ["none", "D", "N, F", "M, D"]
    for ax, k in zip(axes, ("1", "2", "3", "all")):
        values = {(r["policy"], r["variant"]): int(r["found"]) for r in records if r["round"] == k}
        base = values["auto", "G1-1"]
        ax.axvline(0, color=GRAY, lw=1)
        ax.axhline(-3.5, color=GRAY, lw=0.7)
        auto = np.array([values["auto", v] - base for v in VARIANTS])
        fixed = np.array([values["fixed", v] - base for v in VARIANTS])
        y = -np.arange(8)
        ax.barh(y, auto, height=0.56, color=TEAL, label="Original length policy")
        ax.scatter(fixed, y, marker="D", s=25, color=DARK, zorder=5, label="Fixed length")
        span = max(1, np.ptp(np.r_[auto, fixed]))
        for i, value in enumerate(auto):
            offset = 0.06 * span
            ax.text(max(0, value, fixed[i]) + offset, -i, f"{value:+d}", va="center", fontsize=9)
        ax.set_xlim(
            min(auto.min(), fixed.min()) - 0.08 * span, max(auto.max(), fixed.max()) + 0.34 * span
        )
        ax.set_title(("R" + k if k != "all" else "All") + f"   /   base {base:,}", loc="left")
        ax.set_yticks(y, [f"{v}     {labels[int(v[-1])]}" for v in VARIANTS])
        ax.tick_params(axis="y", length=0, pad=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    save(fig, report, "comparison")


def example(archive, parent, role, index, expected):
    offset, local = divmod(int(index), 128)
    key = f"{offset * 128:05}"
    rgb = np.load(archive.old / "cache" / role / (key + ".x.npy"), mmap_mode="r")[local, 12:372]
    t = np.load(archive.bank / "cache" / role / (key + ".y.npy"), mmap_mode="r")[local, 12:372]
    with np.load(archive.prediction(parent, role, offset * 128)) as z:
        pred = np.unpackbits(z["pred"][local], axis=-1).astype(bool)
    valid = (t & 4) > 0
    gt = np.isin(t & 3, [1, 2]) & valid
    pred &= valid
    union = np.sum(gt | pred)
    actual = (gt & pred).sum() / union if union else np.nan
    np.testing.assert_allclose(actual, expected, equal_nan=True)
    return rgb, gt.astype(int) + 2 * pred


def scenes(archive, report, rounds):
    """Use an existing verified candidate, preferring missed events for HH, never a generated scene."""
    fig, axes = plt.subplots(3, 4, figsize=(16, 9))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.8, bottom=0.06, wspace=0.04, hspace=0.55)
    fig.suptitle(
        "Examples from the fixed 15K-NEW candidates", ha="left", x=0.02, weight="bold", fontsize=20
    )
    fig.text(
        0.02,
        0.913,
        "N and F in % of ROI area. Each panel reports raw lane IoU and the archived "
        "28-feature review decision. The overlays use the 30 m mask.",
        fontsize=12,
    )
    labels = ["Low N and F, small |D|", "High N and F, small |D|", "High N, low F", "Low N, high F"]
    palette = ["#00000000", "#f8c638", "#f5326b", "#0cbfa9"]
    fig.legend(
        [Line2D([], [], color=c, lw=6) for c in palette[1:]],
        ["GT only", "Prediction only", "Overlap"],
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.012),
    )
    log = []
    for i, (parent, (d, results)) in enumerate(zip(PARENTS, rounds)):
        reviewed = results["auto", "G1-1"]["selected"]
        for j, case in enumerate(CASE_NAMES):
            ax = axes[i, j]
            ax.set_axis_off()
            if not i:
                ax.text(0, 1.38, labels[j], transform=ax.transAxes, weight="bold", fontsize=13)
            members = d["case"] == case
            if not (members & np.isfinite(d["iou"])).any():
                ax.text(0.1, 0.5, "No candidates", transform=ax.transAxes)
                continue
            pool = members & np.isfinite(d["iou"])
            if case == HH:
                missed = pool & d["critical"] & ~reviewed
                recovered = missed & results["auto", "G1-2"]["selected"]
                if missed.any():
                    pool = recovered if recovered.any() else missed
            # Choose the nearest example to this subset's median (N,F), scaled by fit-free ranges.
            indices = np.flatnonzero(pool)
            nf = np.column_stack([d["N"][pool], d["F"][pool]]).astype(float)
            distance = ((nf - np.median(nf, axis=0)) / np.maximum(np.ptp(nf, axis=0), 1e-12)) ** 2
            k = indices[distance.sum(1).argmin()]
            role = f"R{i + 1}"
            rgb, overlay = example(archive, parent, role, k, d["iou"][k])
            ax.imshow(rgb)
            ax.imshow(
                overlay,
                cmap=ListedColormap(palette),
                interpolation="nearest",
                vmin=0,
                vmax=3,
                alpha=0.85,
            )
            event = ", ".join(key for key in ("near_fn", "near_fp", "off_fp") if d[key][k])
            status = "selected" if reviewed[k] else "omitted"
            if case == HH and results["auto", "G1-2"]["selected"][k]:
                status += "   /   found by G1-2"
            ax.set_title(
                f"{role}    N {100 * d['N'][k]:.4f}    F {100 * d['F'][k]:.4f}    IoU {d['iou'][k]:.3f}\n"
                f"{event or 'No critical event'}   /   {status}",
                loc="left",
                fontsize=10,
            )
            log.append(
                dict(
                    round=i + 1,
                    case=case,
                    index_0based=k,
                    environment=d["environment"][k],
                    **{f: d[f][k] for f in FIELDS},
                    iou=d["iou"][k],
                    events=event,
                    **{v: int(results["auto", v]["selected"][k]) for v in VARIANTS},
                )
            )
    save(fig, report, "examples")
    write_csv(report / "examples.csv", log)


def plot_all(archive, report, rounds):
    scatter(report, rounds)
    deciles(report)
    comparison(report)
    scenes(archive, report, rounds)
