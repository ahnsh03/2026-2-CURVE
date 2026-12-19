"""Policy development only. Model parameters and the four GP outputs are fixed."""

from dataclasses import asdict, dataclass, replace
from itertools import product

import numpy as np
from archive import PARENTS, PRIMARY, check, read, sha
from dataset import csv_out, save_json, training
from enrich import Sampling, fit, pool, sample
from iou_cv import PERIODS, cli, partition, run_pool
from lock_lists import moments
from pool22 import x22
from review_policy import BUDGETS
from search import folds

from quality_estimation.compact_environment import RAW_COLUMNS, CompactSceneEnvironment

PANELS = []
BWEIGHTS = np.array([0.075, 0.15, 0.075, 0.70])


@dataclass(frozen=True)
class Choice:
    mode: str = "gate"
    a: float = 0.50
    b: float = 0.70
    c: float = 0.60
    far: float = 0.25
    off: float = 0.50
    iou: float = 0.0
    sigma: float = 0.0

    @property
    def cuts(self):
        return np.array([self.a, self.b, self.b, self.c])


ORIGINAL = Choice()
IOU = Choice(mode="iou")
SPATIAL = Choice(mode="rank")
PRIOR = Choice(a=0.85, b=0.65, c=0.75)


def ranking(p, z, ref, group, tie):
    mu = z["mean"][:, 0].clip(0, 1)
    lower = mu - p.sigma * np.sqrt(np.maximum(0, z["cov"][:, 0, 0]))
    if p.mode == "iou":
        return np.lexsort((tie, lower))
    w = np.array([1.0, p.far, p.off])
    scores = z["mean"][:, 1:] @ w
    ref_scores = np.sort(ref["mean"][:, 1:] @ w)
    pct = (
        np.searchsorted(ref_scores, scores, "left") + np.searchsorted(ref_scores, scores, "right")
    ) / (2 * len(ref_scores))
    margin = lower - p.cuts[group]
    if p.mode == "margin":
        priority = (1 - p.iou) * pct - p.iou * margin
    else:
        priority = (1 - p.iou) * pct + p.iou * (1 - lower)
    if p.mode in ("margin", "rank"):
        return np.lexsort((tie, -priority))
    check(p.mode == "gate", p.mode)
    outside = margin >= 0
    return np.lexsort((tie, np.where(outside, margin, -priority), outside))


def environments(source):
    keys = list(
        dict.fromkeys(
            read(PRIMARY / "bundle_manifest.json")["ordered_features"][:10] + list(RAW_COLUMNS)
        )
    )
    idx = [keys.index(k) for k in RAW_COLUMNS]
    rows = source.rows("GP_fit")
    stats = []
    for i in range(0, len(rows), 128):
        path = source.old / "cache" / "GP_fit" / f"{i:05}"
        rec = read(path.with_suffix(".json"))
        check(
            rec["ids"] == [r["id"] for r in rows[i : i + 128]]
            and rec["source"] == source.protocol["roles"]["GP_fit"]["sha256"],
            i,
        )
        stats.append(np.load(path.with_suffix(".s.npy"))[:, idx])
    env = CompactSceneEnvironment(PRIMARY / "environment").predict(np.vstack(stats))
    g = np.array([0, 0, 1, 2, 2, 3])[np.where(env["environment_ood"], 5, env["environment_cluster"])]
    return {r["id"]: j for r, j in zip(rows, g, strict=True)}


def balanced(period, seed):
    rng = np.random.default_rng(seed)
    cells = [np.flatnonzero(period == p) for p in PERIODS]
    u = min(len(a) // n for a, n in zip(cells, (8, 1, 1)))
    check(u >= 1, "empty period")
    return np.array(
        [
            np.concatenate([rng.choice(a, n * u, replace=False) for a, n in zip(cells, (8, 1, 1))])
            for _ in range(12)
        ]
    )


def subset(z, ix):
    return {k: v[ix] for k, v in z.items()}


def make_panels(source, work, out, rule):
    PANELS.clear()
    group = environments(source)
    ses = np.array([r["session"] for r in source.rows("GP_cal")])
    for m in PARENTS:
        d = pool(source, out, m)
        _, names, p = training(source, work, m, reserve=True)
        c, res = p["cal"], p["dev"]
        ix = sample(d, np.arange(len(d["x"])), rule)
        gp = fit(d, ix)
        cal_x = x22(c, names)
        z = moments(gp, np.vstack((cal_x, x22(res, names))))
        top = {
            k: np.concatenate([c[k], res[k]])
            for k in ("ids", "session", "period", "group", "critical")
        }
        check(not set(d["session"]) & set(top["session"]), "fit/cal sessions")
        for i, hold in enumerate(folds(ses)):
            held = np.isin(top["session"], ses[hold])
            tr = np.flatnonzero(~held[: len(cal_x)])
            h = np.flatnonzero(held)
            check(not set(top["session"][h]) & set(top["session"][tr]), m)
            PANELS.append(
                (
                    "cal",
                    subset(z, h),
                    subset(z, tr),
                    top["group"][h],
                    top["ids"][h].argsort().argsort(),
                    top["critical"][h],
                    balanced(top["period"][h], 20261219 + i),
                )
            )
        for tr, hold in partition(d, "road"):
            idx = sample(d, tr, rule)
            model = fit(d, idx)
            h = hold[d["kind"][hold] == "reserve"]
            check(not set(d["session"][idx]) & set(d["session"][h]), m)
            ids = d["ids"][h]
            truth = (d["y"][h, 1] > 0) | (d["y"][h, 3] > 0)
            PANELS.append(
                (
                    "road",
                    moments(model, d["x"][h]),
                    moments(model, cal_x),
                    np.array([group[k] for k in ids]),
                    ids.argsort().argsort(),
                    truth,
                    None,
                )
            )


def measure(p):
    hits = np.zeros((3, 4))
    costs = np.zeros_like(hits)
    for kind, z, ref, env, tie, truth, panels in PANELS:
        order = ranking(p, z, ref, env, tie)
        k = len(order) * np.array(BUDGETS) // 100
        j = 1 if kind == "cal" else 2
        hits[j] += truth[order].cumsum()[k - 1]
        costs[j] += k
        if panels is not None:
            pos = order.argsort()
            sub = np.take_along_axis(panels, np.argsort(pos[panels], axis=1), axis=1)
            k = panels.shape[1] * np.array(BUDGETS) // 100
            hits[0] += truth[sub].cumsum(1)[:, k - 1].mean(0)
            costs[0] += k
    precisions = hits / costs
    joint = np.array([0.5, 0.25, 0.25]) @ precisions
    return dict(
        **asdict(p),
        score=float(joint @ BWEIGHTS),
        **{f"precision{pct}": joint[i] for i, pct in enumerate(BUDGETS)},
        balanced20=precisions[0, 3],
        cal20=precisions[1, 3],
        road20=precisions[2, 3],
    )


def choose(rows):
    # Prefer the simpler rule when weighted precision differs by at most 0.2 percentage points.
    peak = max(r["score"] for r in rows)

    def simple(r):
        diff = sum(r[k] != v for k, v in asdict(ORIGINAL).items() if k != "mode")
        return (0 if r["mode"] == "iou" else 1 + diff, -r["score"])

    row = min((r for r in rows if r["score"] >= peak - 0.002), key=simple)
    return Choice(**{k: row[k] for k in asdict(ORIGINAL)})


def search_policies(workers):
    gates = [
        Choice(a=a, b=b, c=c)
        for a, b, c in product(
            (0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90),
            (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80),
            (0.50, 0.60, 0.75),
        )
    ]
    coarse = list(dict.fromkeys([ORIGINAL, IOU, SPATIAL, PRIOR] + gates))
    measured = dict(zip(coarse, run_pool(measure, coarse, workers)))
    best = choose([measured[p] for p in gates])
    proposals = []
    for initial in dict.fromkeys([ORIGINAL, PRIOR, best]):
        proposals += [
            replace(initial, far=f, off=o, iou=a, sigma=b)
            for f, o, a, b in product(
                (0.0, 0.25), (0.25, 0.50, 1.0), (0.0, 0.5, 0.8), (-0.5, 0.0, 0.5)
            )
        ]
        proposals += [
            replace(initial, mode="margin", iou=t, far=f, off=o)
            for t, f, o in product((0.25, 0.5, 0.75, 1.0), (0.0, 0.25), (0.25, 0.5))
        ]
    proposals += [
        Choice(mode="rank", iou=t, far=f, off=o, sigma=b)
        for t, f, o, b in product(
            (0.0, 0.25, 0.50, 0.75, 0.9), (0.0, 0.25), (0.25, 0.5, 1.0), (-0.5, 0.0, 0.5)
        )
    ]
    proposals += [Choice(mode="iou", sigma=b) for b in (-1.0, -0.5, 0.5, 1.0)]
    jobs = [p for p in dict.fromkeys(proposals) if p not in measured]
    measured.update(zip(jobs, run_pool(measure, jobs, workers)))
    ordered = sorted(measured.values(), key=lambda r: -r["score"])
    variants = dict(
        original=ORIGINAL,
        iou=IOU,
        spatial=SPATIAL,
        prior=PRIOR,
        gate=best,
        blend=choose([r for r in ordered if r["mode"] in ("rank", "margin")]),
        optimized=choose(ordered),
    )
    return ordered, {k: asdict(v) for k, v in variants.items()}


def develop(source, work, args):
    r = args.report
    cfg = read(r / "fit.json")
    check(cfg["protocol"] == source.digest, r)
    profiles = {}
    for name in ("base", "selected"):
        make_panels(source, work, args.out, Sampling(**cfg["variants"][name]))
        board, policies = search_policies(args.workers)
        csv_out(r / f"search_{name}.csv", board)
        profiles[name] = policies
        print(name, policies["optimized"], flush=True)
    save_json(
        r / "policy.json",
        dict(
            fit=sha(r / "fit.json"),
            profiles=profiles,
            weights=BWEIGHTS.tolist(),
            budgets=BUDGETS,
            dev=[sha(r / f"search_{n}.csv") for n in profiles],
        ),
    )


if __name__ == "__main__":
    develop(*cli(__doc__))
