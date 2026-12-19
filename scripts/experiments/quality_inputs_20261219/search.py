"""Develop features using only GP_fit session folds and unused GP_cal rows."""

import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from archive import PARENTS, check, read
from dataset import csv_out, save_json, training
from designs import columns, expand, matrix, views
from sources import setup
from study import CUT, W, fit

DEV = {}
PERIODS = ("day", "transition", "night")
PANELS = {"cv80": 0.30, "dev80": 0.35, "cv": 0.20, "dev": 0.15}
REPEATS = 12
SEED = 121912
COSTS = ("mae", "hits")


def folds(sessions):
    rng = np.random.default_rng(SEED)
    unique, inv, cnt = np.unique(sessions, return_inverse=True, return_counts=True)
    split = np.empty(len(unique), int)
    load = np.zeros(3, int)
    for s in np.lexsort((rng.random(len(unique)), -cnt)):
        j = load.argmin()
        load[j] += cnt[s]
        split[s] = j
    return [np.flatnonzero(split[inv] == j) for j in range(3)]


def panels(data, kind):
    rng = np.random.default_rng(SEED)
    pools = [np.flatnonzero(data["period"] == k) for k in PERIODS]
    unit = 85 if kind == "cv" else 50
    samples = []
    for _ in range(REPEATS):
        samples.append(
            np.concatenate(
                [rng.choice(pool, count * unit, replace=False) for pool, count in zip(pools, (8, 1, 1))]
            )
        )
    return {kind: [np.arange(len(data["ids"]))], kind + "80": samples}


def prepare(source, work, parents, *, geometry=False, road=False):
    for m in parents:
        gp, names, parts = training(source, work, m, reserve=True, geometry=geometry)
        for k, d in parts.items():
            d["cols"] = columns(d, names)
            if k != "cal":
                d["panels"] = panels(d, "cv" if k == "fit" else "dev")
                d["tie"] = d["ids"].argsort().argsort()
        fitdata = parts["fit"]
        units = fitdata["session"]
        if road:
            # A single route covers 757 and 1212 in the same sessions. Hold them out together.
            units = np.where(fitdata["road"] == "A2256W000757", "A2256W001212", fitdata["road"])
        holdouts = folds(units)
        parts["folds"] = []
        for h in holdouts:
            t = np.setdiff1d(np.arange(len(fitdata["ids"])), h)
            check(not set(fitdata["session"][t]) & set(fitdata["session"][h]), m)
            parts["folds"].append((t, h))
        check(not set(parts["cal"]["ids"]) & set(parts["dev"]["ids"]), m)
        DEV[m] = gp, parts


def scores(model, cal, xx):
    ref = np.sort(model.predict_mean(cal)[:, 1:] @ W)
    pred = model.predict_mean(xx)
    u = pred[:, 1:] @ W
    rank = (np.searchsorted(ref, u, "left") + np.searchsorted(ref, u, "right")) / (2 * len(ref))
    return np.column_stack((pred[:, 0].clip(0, 1), rank))


def metrics(data, pred):
    mu, rank = pred.T
    margin = mu - CUT[data["group"]]
    # Disjoint numeric ranges encode the same gate and tie ordering as study.choose.
    key = np.where(margin < 0, -1.0 - rank, margin)
    err = abs(mu - data["y"][:, 0])
    critical = data["critical"]
    out = {}
    for panel, samples in data["panels"].items():
        estimates = []
        for idx in samples:
            selected = idx[np.lexsort((data["tie"][idx], key[idx]))[: len(idx) // 5]]
            estimates.append([np.nanmean(err[idx]), np.sum(critical[selected])])
        for k, v in zip(COSTS, np.mean(estimates, axis=0)):
            out[panel + "_" + k] = float(v)
    return out


def one(spec):
    rows = []
    for m, (gp, p) in DEV.items():
        tx, cx, dx = [matrix(p[k]["cols"], spec) for k in ("fit", "cal", "dev")]
        target = p["fit"]["y"]
        oof = np.full((len(tx), 2), np.nan)
        for train, hold in p["folds"]:
            fold = fit(gp, tx[train], target[train], "auto")
            oof[hold] = scores(fold, cx, tx[hold])
        check(np.isfinite(oof).all(), m)
        model = fit(gp, tx, target, "auto")
        dev = scores(model, cx, dx)
        rows.append(dict(parent=m, **metrics(p["fit"], oof), **metrics(p["dev"], dev)))
    return rows


def summary(results):
    def aggregate(rows):
        return {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "parent"}

    ref = aggregate(results["base"])
    summary = []
    for spec, records in results.items():
        metrics = aggregate(records)
        gains = {
            k: sum(w * (metrics[p + "_" + k] / ref[p + "_" + k] - 1) for p, w in PANELS.items())
            * (1 if k == "hits" else -1)
            for k in COSTS
        }
        reward = 50 * (gains["hits"] + gains["mae"])
        summary.append(
            dict(
                spec=spec,
                features=len(expand(spec)),
                passes=1 + len(views(spec)),
                score=reward,
                mae_gain_pct=100 * gains["mae"],
                hit_gain_pct=100 * gains["hits"],
                **metrics,
            )
        )
    return sorted(summary, key=lambda r: (-r["score"], r["features"], r["spec"]))


def initial():
    specs = [
        "original",
        "base",
        "base D",
        "base NF",
        "oldlane",
        "native",
        "base S",
        "base S H",
        "base P",
        "base flip flipT",
        "base light lightT",
        "base shift shiftT",
        "base S P flip flipT",
        "L A",
        "A S",
        "L A S",
        "L A S H",
        "L A S P",
        "L A S P U",
        "L A S H P shape",
        "L A S P H U shape M",
        "weather A S",
        "weather A S H P",
        "rgb A S H P",
        "camera A S",
        "camera A S P",
        "tone A S H P",
        "L A S NF",
        "L A S D",
        "L A S LR Y",
        "L A S shape",
        "L A S M",
        "L A S U",
        "L A S classes",
        "L A S sky",
        "L A S O",
        "L A sharp",
        "L A wide",
        "L A R",
        "L A prob",
        "L A conf",
        "L A sideQ vertQ",
        "L A S conf tail",
        "L A S prob H",
        "L A S paint U LR M",
        "L A P M shape",
        "A S P H shape",
        "A S prob H M shape",
        "A S P H U",
        "L A S native",
        "L A S top",
        "A S H",
        "A S prob",
        "A prob",
        "A S shape",
        "S",
        "S H",
        "size Q",
        "size Q prob",
        "S H P U",
        "L S H P U",
        "L A S H P U classes LR Y",
        "L A S H P U classes LR Y sky",
        "L A S H P U classes LR Y sky NF",
        "rgb oldlane S H U P",
        "camera A S H P U",
        "L A S prob H P U M classes",
        "L A S H P U shape classes O sky",
        "A S H P U shape classes",
        "A S H P U shape classes O sky",
        "A S H P U shape classes O sky top",
    ]
    for v in ("flip", "shift", "light"):
        for x in ("L A", "A S", "L A S", "L A S P H", "A S H P U shape classes", "camera A S H P U"):
            specs.extend(
                [x + " " + v, x + " " + v + " " + v + "T", x + " " + v + " " + v + "B " + v + "F"]
            )
    for x in ("L A", "A S", "L A S", "L A S H P", "A S H P U shape classes"):
        specs.extend(
            [
                x + " flip flipT light lightT",
                x + " flip flipT shift shiftT",
                x + " flip flipT shift shiftT light lightT",
            ]
        )
    return specs


def unique(specs, existing):
    keys = {tuple(sorted(expand(k))) for k in existing}
    for s in specs:
        k = tuple(sorted(expand(s)))
        if k not in keys:
            keys.add(k)
            yield s


def search(specs, results, work, tag, workers):
    start = time.perf_counter()
    jobs = list(unique(specs, results))
    print(tag, len(jobs), "new candidates", flush=True)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for i, (k, v) in enumerate(zip(jobs, pool.map(one, jobs))):
            results[k] = v
            if i % 20 == 0:
                print(i + 1, round(time.perf_counter() - start, 1), flush=True)
    board = summary(results)
    save_json(work / ("dev-" + tag + ".json"), results)
    csv_out(work / ("dev-" + tag + ".csv"), board)
    for p in range(1, 5):
        print(
            "passes",
            p,
            [(round(row["score"], 2), row["spec"]) for row in board if row["passes"] == p][:4],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--tag", default="start")
    parser.add_argument("--prior")
    parser.add_argument("--list")
    source, work, args = setup(parser)
    prepare(source, work, PARENTS, geometry=args.tag != "start")
    results = read(work / ("dev-" + args.prior + ".json")) if args.prior else {}
    specs = read(work / ("proposals-" + args.list + ".json")) if args.list else initial()
    search(specs, results, work, args.tag, args.workers)
