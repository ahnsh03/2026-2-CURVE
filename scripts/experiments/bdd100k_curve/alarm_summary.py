"""Summarize single-frame threshold diagnostics and distinguish them from fixed-budget comparisons."""

import time
from collections import defaultdict

from bddio import check, readrows, rows, seal, verify
from review_alarm import NAMES, Z
from review_blocks import FOLDS, REPEAT
from review_robust import stats
from role_eval import average


def main():
    verify(Z / "alarm.done")
    if (Z / "summary.done").exists():
        verify(Z / "summary.done")
        return
    by_arm = defaultdict(list)
    fields = (
        "share",
        "absolute_gap",
        "precision",
        "recall",
        "full_recall",
        "day_share",
        "night_share",
    )
    for i in range(FOLDS * REPEAT):
        p = Z / "rotations" / f"{i:03d}"
        verify(p.with_suffix(".done"))
        tab = readrows(p.with_suffix(".csv"))
        check(len(tab) == 6 * len(NAMES), "arm count")
        for r in tab:
            d, m = r["detector"], r["method"]
            check(
                int(r["n"]) == 8000 and int(r["hits"]) <= int(r["selected"]), "counts"
            )
            for field in fields:
                by_arm[d, m, field].append(float(r[field]))
    rows(Z / "summary.csv", stats(by_arm, ("detector", "method", "metric")))
    out = []
    for r in readrows(Z / "fixed.csv"):
        out.append(
            dict(
                case=r["case"],
                method=r["method"],
                seed=r["seed"],
                **{k: float(r[k]) for k in fields},
            )
        )
    rows(Z / "comparison.csv", average(out, ("case", "method")))
    seal(
        Z / "summary.done",
        [Z / "alarm.done", Z / "summary.csv", Z / "comparison.csv"],
        unix=time.time(),
    )


if __name__ == "__main__":
    main()
