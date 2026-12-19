"""Sensitivity to pooling out-of-fold predictions, using GP_fit only. Never reselect a recipe."""

import argparse
from pathlib import Path

import numpy as np
from archive import PARENTS, check, read
from blind import check_plan
from dataset import csv_out
from designs import matrix
from search import DEV, metrics, prepare, scores
from sources import setup
from study import fit


def analyze(source, work, report):
    plan = check_plan(source, work)
    board = read(work / "dev-compact.json")
    raw = []
    for road in (False, True):
        prepare(source, work, PARENTS, geometry=True, road=road)
        for model in ("old28", "base25", "single", "double", "small", "multi"):
            spec = plan["recipes"][model]["spec"]
            for m, (gp, p) in DEV.items():
                d = p["fit"]
                tx = matrix(d["cols"], spec)
                cx = matrix(p["cal"]["cols"], spec)
                pred = np.full((len(tx), 2), np.nan)
                for fold, (t, h) in enumerate(p["folds"], 1):
                    check(not set(d["session"][t]) & set(d["session"][h]), fold)
                    if road:
                        check(not set(d["road"][t]) & set(d["road"][h]), fold)
                    pred[h] = scores(fit(gp, tx[t], d["y"][t], "auto"), cx, tx[h])
                    measure = metrics({**d, "panels": {"fold": [h]}}, pred)
                    raw.append(
                        dict(
                            parent=m,
                            model=model,
                            unit="road" if road else "session",
                            fold=fold,
                            fit=len(t),
                            test=len(h),
                            review=len(h) // 5,
                            critical=d["critical"][h].sum(),
                            found=int(measure["fold_hits"]),
                            MAE=measure["fold_mae"],
                        )
                    )
                if not road:
                    reference = next(x for x in board[spec] if x["parent"] == m)
                    for k, v in metrics(d, pred).items():
                        np.testing.assert_allclose(v, reference[k], atol=1e-10, rtol=0)
    report.mkdir(exist_ok=True, parents=True)
    csv_out(report / "within_folds.csv", raw)
    for unit in ("session", "road"):
        for name in ("old28", "base25", "single", "double", "small", "multi"):
            subset = [r for r in raw if r["model"] == name and r["unit"] == unit]
            print(
                unit,
                name,
                sum(r["found"] for r in subset),
                sum(r["review"] for r in subset),
                np.average([r["MAE"] for r in subset], weights=[r["test"] for r in subset]),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    source, work, args = setup(parser)
    analyze(source, work, args.report)
