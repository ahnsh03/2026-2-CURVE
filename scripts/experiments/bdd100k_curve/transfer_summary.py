"""Summarize target-domain label cost and cross-check matched fits between studies 15/19."""

import time
from collections import defaultdict

import numpy as np
from bddio import check, readrows, rows, seal, verify
from review_blocks import FOLDS, REPEAT, V
from review_robust import stats
from review_transfer import Y


def main():
    verify(Y / "transfer.done")
    verify(V / "blocks.done")
    if (Y / "summary.done").exists():
        verify(Y / "summary.done")
        return
    totals = defaultdict(list)
    diff = defaultdict(list)
    count = 0
    for i in range(FOLDS * REPEAT):
        raw = V / "rotations" / f"{i:03d}.csv"
        table = {
            (r["detector"], int(r["seed"]), int(r["labels"])): r
            for r in readrows(raw)
            if r["method"] == "gp11" and r["acquisition"] == "random"
        }
        p = Y / "rotations" / f"{i:03d}.csv"
        verify(p.with_suffix(".done"))
        models = defaultdict(dict)
        for r in readrows(p):
            model, seed, n, arm = (
                r["detector"],
                int(r["seed"]),
                int(r["target_labels"]),
                r["method"],
            )
            models[model, seed, n][arm] = r
            for k in (
                "mae",
                "bias",
                "rmse",
                "precision",
                "recall",
                "alert_share",
                "alert_precision",
                "alert_recall",
            ):
                totals[model, n, arm, k].append(float(r[k]))
            if arm == "target_gp":
                other = table[model, seed, n]
                for k in ("mae", "precision", "recall"):
                    np.testing.assert_allclose(float(other[k]), float(r[k]), atol=1e-12)
                count += 1
        for (m, seed, n), d in models.items():
            if not n:
                continue
            for a, b in [
                ("affine", "target_gp"),
                ("residual_gp", "target_gp"),
                ("target_gp", "isotonic"),
                ("offset", "affine"),
            ]:
                for col in ("mae", "precision"):
                    diff[m, n, a, b, col].append(float(d[a][col]) - float(d[b][col]))
    check(count == 3600, "matched trial count")
    rows(
        Y / "summary.csv",
        stats(totals, ("detector", "target_labels", "method", "metric")),
    )
    rows(
        Y / "paired.csv", stats(diff, ("detector", "target_labels", "a", "b", "metric"))
    )
    seal(
        Y / "summary.done",
        [Y / "transfer.done", Y / "summary.csv", Y / "paired.csv"],
        replayed=count,
        unix=time.time(),
    )


if __name__ == "__main__":
    main()
