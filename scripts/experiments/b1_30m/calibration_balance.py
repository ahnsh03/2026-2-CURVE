"""One secondary sensitivity check. Equal environment mass in calibration, no test input to fit."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from archive_input import check, read, sha
from build import write_json
from pair_metrics import part


def cells(path, ids):
    rows = {r["id"]: r for r in map(json.loads, path.open())}
    groups = np.asarray(
        [rows[i]["weather"] + "_" + part(int(rows[i]["hour"])) for i in ids]
    )
    check(len(np.unique(groups)) == 18, "missing weather/daypart")
    return groups


def fit_interval(resid, groups):
    check(np.isfinite(resid).all(), "undefined calibration residual")
    counts = Counter(groups.tolist())
    order = np.argsort(resid)
    weights = np.array([1 / counts[g] for g in groups[order]])
    rank = np.cumsum(weights) / weights.sum()
    return resid[order[np.searchsorted(rank, [0.05, 0.95])]]


def compare(folder, locked, dest):
    meta = read(folder / "summary.json")
    check(
        sha(folder / "GP_cal.npz") == meta["inputs"]["GP_cal"], "calibration identity"
    )
    with np.load(folder / "GP_cal.npz") as cal:
        groups = cells(locked / "GP_cal.jsonl", cal["ids"])
        err = (cal["y"][:, 0] - cal["mean"][:, 0].clip(0, 1)) / cal["sd"]
        q = fit_interval(err, groups)
        np.testing.assert_allclose(np.quantile(err, [0.05, 0.95]), meta["interval"])
        result = {
            "scope": "secondary sensitivity only",
            "calibration_count": Counter(groups.tolist()),
            "interval": q.tolist(),
            "gp": meta["gp_sha256"],
        }
    check(
        sha(folder / "fixed_test.npz") == meta["inputs"]["fixed_test"], "test identity"
    )
    with np.load(folder / "fixed_test.npz") as test:
        test_groups = cells(locked / "fixed_test.jsonl", test["ids"])
        center = test["mean"][:, 0].clip(0, 1)
        y = test["y"][:, 0]
        left, right = (center[:, None] + test["sd"][:, None] * q).clip(0, 1).T

        def metrics(ix):
            return {
                "n": int(ix.sum()),
                "coverage90": float(
                    ((left[ix] <= y[ix]) & (y[ix] <= right[ix])).mean()
                ),
                "width90": float(np.mean(right[ix] - left[ix])),
            }

        result["fixed"] = metrics(np.isfinite(y))
        result["daypart"] = {
            p: metrics(np.isfinite(y) & np.char.endswith(test_groups, "_" + p))
            for p in ("day", "transition", "night")
        }
    write_json(dest, result)
    print(result["fixed"], result["daypart"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for x in ("folder", "locked", "dest"):
        p.add_argument(x, type=Path)
    compare(**vars(p.parse_args()))
