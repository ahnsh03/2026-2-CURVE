"""Stages 1 and 2 share the exact same frozen GP_fit splits. No review outcomes."""

import argparse
import csv
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from archive import PARENTS, check, sha
from dataset import csv_out, save_json, training
from designs import BLOCKS as PRIOR_BLOCKS
from designs import VIEWS, by, columns
from scipy.stats import spearmanr
from search import folds
from sources import setup

from quality_estimation.spatial_gp import SpatialQualityGP

BLOCKS = PRIOR_BLOCKS.copy()
BLOCKS.update(
    onlyN=("N",),
    onlyF=("F",),
    MD=("meanNF", "x28"),
    nearU=by("near", "miss core_err"),
    farU=by("far", "miss core_err"),
    sides=by("left right", "purity1"),
    leakage=by("middle bottom", "spill1"),
    gapQ=by("left middle", "gap_soft1"),
    sideU=by("left right", "unsupported"),
)
TWENTY = "L A S P U classes LR Y vertQ"
BASE = dict(kernel_mode="isotropic", length_multiplier=4.0, noise_variance=0.02, task_correlation=0.5)
PERIODS = ("day", "transition", "night")
DATA = {}


def expand(spec):
    names = tuple(v for block in spec.split() for v in BLOCKS[block])
    check(names and len(set(names)) == len(names), spec)
    return names


def matrix(values, spec):
    x = np.column_stack([values[k] for k in expand(spec)])
    check(np.isfinite(x).all(), spec)
    return x


def views(spec):
    return [v for v in VIEWS if any("." + v + "_" in k for k in expand(spec))]


def unique(specs, existing):
    seen = {frozenset(expand(s)) for s in existing}
    for s in specs:
        key = frozenset(expand(s))
        if key not in seen:
            seen.add(key)
            yield s


def cli(doc):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    return setup(p)


def feature_map(d, names):
    x = columns(d, names)
    x["meanNF"] = (x["N"] + x["F"]) * 0.5
    return x


def partition(d, unit):
    key = d[unit]
    if unit == "road":
        key = np.where(key == "A2256W000757", "A2256W001212", key)
    result = []
    for h in folds(key):
        t = np.setdiff1d(np.arange(len(key)), h)
        for tag in {"session", unit}:
            check(not set(d[tag][t]) & set(d[tag][h]), tag)
        result.append((t, h))
    np.testing.assert_array_equal(np.sort(np.concatenate([h for _, h in result])), np.arange(len(key)))
    return result


def prepare(source, work):
    audit = []
    for m in PARENTS:
        _, names, parts = training(source, work, m, geometry=True)
        d = parts["fit"]
        check(len(d["y"]) == 1400 and np.isfinite(d["y"]).all(), m)
        split = {key: partition(d, key) for key in ("session", "road")}
        for key, pairs in split.items():
            for i, (t, h) in enumerate(pairs):
                audit.append(
                    dict(
                        parent=m,
                        split=key,
                        fold=i,
                        train=len(t),
                        hold=len(h),
                        sessions=len(set(d["session"][h])),
                        roads=" ".join(sorted(set(d["road"][h]))),
                    )
                )
        d["cols"] = feature_map(d, names)
        d["masks"] = [d["period"] == p for p in PERIODS]
        # Average uniform-frame and 80:10:10 standardized errors without random resampling.
        d["weight"] = 0.5 / len(d["y"]) + 0.5 * sum(
            mask * target / mask.sum() for mask, target in zip(d["masks"], (0.8, 0.1, 0.1))
        )
        np.testing.assert_allclose(d["weight"].sum(), 1.0)
        DATA[m] = (d, split)
    return audit


def summarize(d, pred):
    check(np.isfinite(pred).all(), "out-of-fold predictions")
    mu, y = pred[:, 0].clip(0, 1), d["y"]
    err = np.abs(mu - y[:, 0])
    aux = np.abs(pred[:, 1:] - y[:, 1:]).mean(0)
    return dict(
        mae=err @ d["weight"],
        raw_mae=err.mean(),
        rmse=np.sqrt(err**2 @ d["weight"]),
        rho=spearmanr(mu, y[:, 0]).statistic,
        **{k: err[a].mean() for k, a in zip(PERIODS, d["masks"])},
        **dict(zip(("near", "far", "off"), aux)),
    )


def merge(rows):
    return {k: np.mean([r[k] for r in rows]) for k in rows[0]}


def aggregate(spec, stats):
    combined = merge(list(stats.values()))
    return dict(
        spec=spec,
        features=len(expand(spec)),
        passes=1 + len(views(spec)),
        **combined,
        **{
            key + "_mae": merge([s for (m, u), s in stats.items() if u == key])["mae"]
            for key in ("session", "road")
        },
        **{m: merge([s for (p, u), s in stats.items() if p == m])["mae"] for m in PARENTS},
    )


def order(r):
    return (r["mae"], r["rmse"], -r["rho"], r["passes"], r["features"], r["spec"])


def evaluate(spec):
    stats = {}
    for m, (d, split) in DATA.items():
        x = matrix(d["cols"], spec)
        for unit, pairs in split.items():
            oof = np.full_like(d["y"], np.nan)
            for t, h in pairs:
                gp = SpatialQualityGP(**BASE).fit(x[t], d["y"][t])
                oof[h] = gp.predict_mean(x[h])
            stats[m, unit] = summarize(d, oof)
    return aggregate(spec, stats)


def run_pool(fn, jobs, workers):
    start = perf_counter()
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        for i, value in enumerate(pool.map(fn, jobs), 1):
            if i == 1 or i % 20 == 0 or i == len(jobs):
                print(i, "/", len(jobs), round(perf_counter() - start, 2), flush=True)
            yield value


def neighbors(spec):
    parts = spec.split()
    for j in range(len(parts)):
        if len(parts) > 1:
            yield " ".join(parts[:j] + parts[j + 1 :])
    for block in (
        "NF MD onlyN onlyF D drive P S H U A L LR Y vertQ classes prob amb "
        "sideQ gapQ nearU farU sides leakage sideU farP shape support band pieces "
        "flipT lightY shiftT"
    ).split():
        if not set(expand(spec)) & set(BLOCKS[block]):
            yield spec + " " + block


def search(source, work, args):
    audit = prepare(source, work)
    csv_out(args.report / "folds.csv", audit)
    # Only read column recipes, never the old mixed quality/review scores.
    previous = (
        Path(__file__).resolve().parents[3]
        / "docs/experiments/quality-inputs-20261219/results/dev-compact.csv"
    )
    with previous.open() as stream:
        specs = [r["spec"] for r in csv.DictReader(stream)]
    check(len(list(unique(specs, []))) == len(specs) == 636, previous)
    rows = []
    controls = list(neighbors(TWENTY)) + list(neighbors(TWENTY + " NF"))
    for cycle in range(3):
        if cycle:
            seeds = [rows[0], next(r for r in rows if r["passes"] == 1), rows[1]]
            proposed = [s for seed in seeds for s in neighbors(seed["spec"])]
            specs = list(
                unique((controls if cycle == 1 else []) + proposed, [r["spec"] for r in rows])
            )
        print("round", cycle, len(specs), flush=True)
        new = [dict(cycle=cycle, **r) for r in run_pool(evaluate, specs, args.workers)]
        rows = sorted(rows + new, key=order)
        print(rows[:3], flush=True)
    csv_out(args.report / "features.csv", rows)
    chosen = [r["spec"] for r in rows[:3]]
    save_json(
        args.report / "shortlist.json",
        dict(
            specs=chosen,
            baseline=BASE,
            input_sha256=sha(previous),
            protocol=source.digest,
            count=len(rows),
        ),
    )


if __name__ == "__main__":
    search(*cli(__doc__))
