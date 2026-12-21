"""Score frozen ranks. Keep a fresh holdout and previously inspected val separate."""

import os
import zipfile
from pathlib import Path

import numpy as np
from bddio import (
    A,
    C,
    D,
    binary,
    check,
    read,
    readrows,
    rows,
    save,
    seal,
    sha,
    verify,
)
from evaluate import compute, stat
from geometry_context import BRANCHES, DESIGN, GRID, HELD, PHASE, H
from geometry_rank import data
from metrics import counts, score
from plots import BLUE, GREY, INK, TEAL, axes, board, finish


def fresh(ids):
    archive = Path(os.environ["DATA"]) / "archives/ll_seg_annotations.zip"
    check(
        sha(archive) == read(D / "sources.json")["ll_seg_annotations"]["sha256"],
        "wrong archive",
    )
    with zipfile.ZipFile(archive) as z:
        m = {
            Path(q.filename).stem: q
            for q in z.infolist()
            if q.filename.endswith(".png") and Path(q.filename).parent.name == "train"
        }
        gt = np.empty((len(ids), 28800), np.uint8)
        for j, i in enumerate(ids):
            gt[j] = np.packbits(binary(z.read(m[i]))[0])
    table = data(HELD)
    np.testing.assert_array_equal(ids, table["ids"])
    y = score(table["masks"], gt)
    save(H / f"{HELD}_truth.npz", ids=ids, **y)
    return y


def paired(d):
    g = np.random.default_rng(DESIGN["seed"])
    a = np.asarray([d[g.integers(len(d), size=len(d))].mean() for _ in range(2000)])
    return np.quantile(a, [0.025, 0.975])


def evaluate():
    status = verify(C / f"{PHASE}_rank.done")
    if (C / f"{PHASE}_evaluated.done").exists():
        verify(C / f"{PHASE}_evaluated.done")
        return
    totals = []
    detail = []
    for split in [HELD, "val"]:
        with np.load(H / (split + "_scores.npz")) as f:
            z = {k: f[k] for k in f.files}
        ids = z["ids"]
        if split == HELD:
            fresh_ids = readrows(D / (HELD + ".csv"))
            for field in ["id", "sha256"]:
                h = {v[field] for v in fresh_ids}
                check(len(h) == len(ids), "duplicate")
                for r in ["val", "qa", "train", "dev", "gp"] + (
                    ["holdout"] if GRID else []
                ):
                    check(
                        not h.intersection(x[field] for x in readrows(D / f"{r}.csv")),
                        "overlap",
                    )
            y = fresh(ids)
            check(
                (H / f"{HELD}_truth.npz").stat().st_mtime > status["sealed_unix"],
                "unsealed GT",
            )
        else:
            verify(C / "bdd_evaluated.done")
            with np.load(A / "bdd_truth.npz") as a:
                np.testing.assert_array_equal(a["ids"], ids)
                y = {k: a[k] for k in a.files}
        n = len(ids)
        valid = np.isfinite(y["iou"])
        print(split, counts(y))
        rows(
            H / (split + "_ledger.csv"),
            (
                dict(
                    id=ids[i],
                    iou=y["iou"][i],
                    event=y["event"][i],
                    low=y["low"][i],
                    **{k: z[k][i] for k in z if k != "ids"},
                )
                for i in range(n)
            ),
        )
        for branch in BRANCHES:
            errors = []
            for mode, seed in [("iou", 42), ("iou", 43), ("iou", 44), ("spatial", 42)]:
                key = f"{branch}_{mode}_{seed}"
                pred = z[key]
                ranks = z["rank_" + key]
                np.testing.assert_array_equal(
                    np.lexsort((ids, pred)), np.argsort(ranks)
                )
                q = compute(y, np.flatnonzero(ranks <= n // 5))
                fields = dict(valid=valid.sum(), mae="", rmse="", spearman="")
                if mode == "iou":
                    fields = stat(y["iou"], pred)
                    errors.append(np.abs(pred[valid] - y["iou"][valid]))
                detail.append(
                    dict(
                        split=split,
                        branch=branch,
                        mode=mode,
                        seed=seed,
                        low=int(y["low"].sum()),
                        **fields,
                        **q,
                    )
                )
            avg_err = np.mean(errors, axis=0)
            if branch == BRANCHES[0]:
                base = avg_err
            low, high = paired(avg_err - base)
            rec = dict(
                split=split,
                branch=branch,
                n=n,
                valid=valid.sum(),
                mean_iou=np.nanmean(y["iou"]),
                important=y["event"].sum(),
                low=y["low"].sum(),
                k=n // 5,
                mae_delta=(avg_err - base).mean(),
                ci_low=low,
                ci_high=high,
                spatial_hits=detail[-1]["hits"],
                spatial_low_hits=detail[-1]["low_hits"],
            )
            for field in ["mae", "rmse", "spearman", "hits", "low_hits", "low_recall"]:
                a = [r[field] for r in detail[-4:-1]]
                rec[field] = np.mean(a)
                rec[field + "_std"] = np.std(a, ddof=1)
            if GRID:
                ent = compute(y, np.flatnonzero(z["rank_Entropy"] <= n // 5))
                rec["entropy_hits"] = ent["hits"]
                rec["entropy_low_hits"] = ent["low_hits"]
            totals.append(rec)
    rows(H / "by_seed.csv", detail)
    rows(H / "comparison.csv", totals)
    seal(
        C / f"{PHASE}_evaluated.done",
        [
            H / p
            for p in [
                "by_seed.csv",
                "comparison.csv",
                f"{HELD}_ledger.csv",
                "val_ledger.csv",
                f"{HELD}_truth.npz",
            ]
        ]
        + [C / f"{PHASE}_rank.done"],
    )


def plot():
    verify(C / f"{PHASE}_evaluated.done")
    r = readrows(H / "comparison.csv")
    f = board(
        "11    /    IMAGE GRID" if GRID else "10    /    CAMERA GEOMETRY",
        "Do eight equal regions improve the IoU estimate?"
        if GRID
        else "Does a fixed hood boundary help on real roads?",
        "We changed only the image measurements. The lane model, labeled examples and review budget stayed fixed.",
    )
    for j, (field, title) in enumerate(
        [
            ("mae", "IoU estimation error  /  lower is better"),
            ("low_recall", "Low-IoU recall  /  higher is better"),
        ]
    ):
        ax = axes(f, [0.1 + 0.467 * j, 0.243, 0.365, 0.415])
        ax.set_title(title, size=14, color=INK, pad=19, weight="bold")
        for i, (branch, label, c) in enumerate(
            zip(
                BRANCHES,
                ["Whole image · 11", "Whole + grid · 55", "Whole + PCA · 23"]
                if GRID
                else ["MORAI regions · 20", "No hood cutout · 20", "Whole image · 11"],
                [GREY, TEAL, BLUE],
            )
        ):
            group = [t for t in r if t["branch"] == branch]
            x = np.arange(2) + (i - 1) * 0.275
            y = [float(t[field]) for t in group]
            ax.bar(x, y, color=c, width=0.246, label=label)
            for xi, v in zip(x, y):
                ax.text(
                    xi,
                    v,
                    f"{v:.4f}" if j == 0 else f"{v:.2%}",
                    size=10.7,
                    va="bottom",
                    ha="center",
                    color=c,
                    weight="bold",
                )
        ax.set_xticks(
            [0, 1],
            [
                "Second holdout\n5,000 frames"
                if GRID
                else "Fresh holdout\n5,000 frames",
                "Previously seen val\n10,000 frames",
            ],
            size=12,
        )
        if j:
            from matplotlib.ticker import PercentFormatter

            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
            ax.set_ylim(0, 1.2 * max(float(v[field]) for v in r))
        else:
            ax.set_ylim(0, 1.2 * max(float(v[field]) for v in r))
    f.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.788),
        ncol=3,
        frameon=False,
    )
    finish(
        f,
        "equal_grid" if GRID else "camera_geometry",
        "Means over three GP draws of 1,400 training frames each. Low IoU is below 0.25. The top 20% are reviewed. Each split uses its original masks.",
    )


if __name__ == "__main__":
    evaluate()
    plot()
