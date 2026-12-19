"""Check an independent CPU replay from the same measurements against the published report."""

import argparse
import csv
from pathlib import Path

from archive import check, read, sha


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def compare(reference, replay):
    plan = read(reference / "plan.json")
    check(plan == read(replay / "plan.json"), "plan or development differences")
    a = reference / "results"
    b = replay / "results"
    paths = sorted(a.glob("*.csv"))
    check({p.name for p in paths} == {p.name for p in b.glob("*.csv")}, "tables")
    expected = {
        "performance": 5 * len(plan["recipes"]),
        "selections": 4 * len(plan["recipes"]),
        "fixed_lists": 60,
        "fixed_roads": 60,
        "dev-compact": 636,
        "dev-roads": 68,
    }
    for path in paths:
        other = b / path.name
        rows = table(path)
        if path.stem in expected:
            check(len(rows) == expected[path.stem], path)
        if path.name == "timings.csv":

            def stable(items):
                return [{k: v for k, v in row.items() if not k.endswith("_s")} for row in items]

            check(stable(rows) == stable(table(other)), other)
        else:
            check(sha(path) == sha(other), other)
        print("OK", path.stem, len(rows))
    print("All recipes, development outcomes, numerical results and review digests matched.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    compare(args.reference, args.replay)
