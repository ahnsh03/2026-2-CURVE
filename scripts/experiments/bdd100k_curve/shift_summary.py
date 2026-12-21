"""Summarize matched changes in environment representation across fixed assignments."""

import time
from collections import defaultdict

from bddio import check, readrows, rows, seal, verify
from review_blocks import FOLDS, REPEAT
from review_robust import stats
from review_shift import X

FIELDS = (
    "mae",
    "bias",
    "iso_mae",
    "gp11_recall",
    "gp11_count",
    "mass_recall",
    "mass_precision",
    "mass_full_miss_recall",
    "gp18_mass_recall",
    "gp18_mass_precision",
    "gp18_mass_full_miss_recall",
    "confidence_recall",
)


def main():
    verify(X / "shift.done")
    if (X / "summary.done").exists():
        verify(X / "summary.done")
        return
    base = defaultdict(list)
    diffs = defaultdict(list)
    for i in range(FOLDS * REPEAT):
        p = X / "rotations" / f"{i:03d}"
        verify(p.with_suffix(".done"))
        table = defaultdict(dict)
        tests = defaultdict(set)
        for row in readrows(p.with_suffix(".csv")):
            d, s, g, policy = row["detector"], row["seed"], row["group"], row["policy"]
            table[d, s, g][policy] = row
            tests[d, s, policy].add(row["rank_hash"])
            for k in FIELDS:
                base[d, policy, g, k].append(float(row[k]))
            if g == "all":
                for k in ("gp11", "confidence", "mass", "gp18_mass"):
                    check(int(row[k + "_count"]) == 1600, "unequal review")
        check(
            len(table) == 54
            and len(tests) == 30
            and all(len(v) == 1 for v in tests.values()),
            "different global rankings",
        )
        for (d, s, g), group in table.items():
            check(len(group) == 5, "missing calibration arm")
            check(
                len(set(v["confidence_hits"] for v in group.values())) == 1,
                "confidence drift",
            )
            for a, b in [
                ("day_plus", "day"),
                ("dry_plus", "dry"),
                ("mixed", "day"),
                ("mixed", "dry"),
            ]:
                for k in FIELDS:
                    diffs[d, a, b, g, k].append(float(group[a][k]) - float(group[b][k]))
    check(all(len(v) == 3 * FOLDS * REPEAT for v in base.values()), "incomplete cells")
    rows(X / "summary.csv", stats(base, ("detector", "policy", "group", "metric")))
    rows(X / "paired.csv", stats(diffs, ("detector", "a", "b", "group", "metric")))
    seal(
        X / "summary.done",
        [X / "shift.done", X / "summary.csv", X / "paired.csv"],
        unix=time.time(),
    )


if __name__ == "__main__":
    main()
