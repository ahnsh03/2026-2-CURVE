"""Independent consistency checks on the exported report. Takes no image data."""

import csv
import sys
from pathlib import Path

import numpy as np
from archive import check, read, sha
from review_policy import BUDGETS


def records(root, name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def validate(root):
    seal = read(root / "seal.json")
    check(
        sha(root / "lists.csv") == seal["lists"] and sha(root / "recipes.json") == seal["recipes"],
        "seal",
    )
    for name, digest in seal["inputs"]["reports"].items():
        check(sha(root / name) == digest, name)
    for name, key in (("features", "shortlist"), ("gp_search", "model"), ("policies", "policy")):
        check(len(records(root, name)) == read(root / (key + ".json"))["count"], name)
    perf = {(r["panel"], r["model"]): r for r in records(root, "performance")}
    budgets = {(r["panel"], r["model"], r["pct"]): r for r in records(root, "budgets")}
    for (n, m), row in perf.items():
        for p in BUDGETS:
            s = budgets[n, m, str(p)]
            check(int(s["reviewed"]) == int(row["n"]) * p // 100, (n, m, p))
            check(int(s["found"]) <= min(int(row["critical"]), int(s["reviewed"])), s)
        check(row["found"] == budgets[n, m, "20"]["found"], row)
        if n == "CUM":
            for key in ("found", "reviewed", "defined", "critical", "n", "undefined_picked"):
                check(
                    int(row[key]) == sum(int(perf["R" + str(i), m][key]) for i in (1, 2, 3)), (key, m)
                )
            check(row["defined"] == "44189" and row["critical"] == "6399", m)
        if m in read(root / "policy.json")["variants"]:
            for key in ("mae", "rmse", "rho", "coverage90", "near_mae", "far_mae", "off_mae"):
                check(row[key] == perf[n, "stage2"][key], (n, m, key))
    for row in records(root, "paired"):
        n, m, ref, metric = (row[k] for k in ("panel", "model", "reference", "metric"))
        if metric == "mae":
            delta = float(perf[n, m]["mae"]) - float(perf[n, ref]["mae"])
        else:
            pct = metric[5:]
            delta = (int(budgets[n, m, pct]["found"]) - int(budgets[n, ref, pct]["found"])) / (
                4 if n == "FIXED" else 1
            )
        np.testing.assert_allclose(float(row["delta"]), delta, atol=2e-10, rtol=0)
    for row in records(root, "reload"):
        check(float(row["max_delta"]) < 1e-9, row)
    for model in ("stage2", "threshold", "stage3"):
        subset = [
            r
            for r in records(root, "profile")
            if r["panel"] == "CUM" and r["model"] == model and r["by"] == "iou"
        ]
        check(sum(int(r["found"]) for r in subset) == int(perf["CUM", model]["found"]), model)
    for image in ("ablation", "stages", "transfer"):
        check((root / (image + ".png")).stat().st_size > 10000, image)
    print(
        "Validated",
        len(perf),
        "results,",
        len(budgets),
        "budgets,",
        len(records(root, "paired")),
        "intervals",
    )


if __name__ == "__main__":
    validate(Path(sys.argv[1]))
