"""Stage 3. Change the ordering only. All policies receive the same frozen moments."""

from dataclasses import asdict, dataclass, replace
from itertools import product

import numpy as np
from archive import PARENTS, check, read, sha
from dataset import csv_out, save_json, training
from iou_cv import PERIODS, SpatialQualityGP, cli, feature_map, matrix, run_pool
from search import folds
from study import CUT, W

BUDGETS = (5, 10, 15, 20)
REPS = 12
PANELS = []


@dataclass(frozen=True)
class Policy:
    # Gate center, half difference of the two historic environmental bands.
    center: float = 0.60
    gap: float = 0.10
    far: float = 0.25
    off: float = 0.5
    lower: float = 0.0
    bonus: float = 0.0
    blend: float = 0.0
    mode: str = "gate"

    @property
    def cut(self):
        return np.round(self.center + self.gap * np.array([-1, 1, 1, 0]), 8)

    @property
    def weights(self):
        return np.array([1.0, self.far, self.off])


DEFAULT = Policy()
IOU = Policy(mode="iou")
SPATIAL = Policy(mode="spatial")


def risk(means, cov, p):
    score = means[:, 1:] @ p.weights
    if p.bonus:
        var = np.einsum("i,nij,j->n", p.weights, cov[:, 1:, 1:], p.weights)
        score += p.bonus * np.sqrt(np.maximum(var, 0))
    return score


def order_by_policy(d, ref, p):
    pred, cov = d["mean"], d["cov"]
    mu = pred[:, 0].clip(0, 1)
    bound = mu - p.lower * np.sqrt(np.maximum(cov[:, 0, 0], 0))
    if p.mode == "iou":
        return np.lexsort((d["tie"], bound))
    calib = np.sort(risk(ref["mean"], ref["cov"], p))
    value = risk(pred, cov, p)
    pct = (np.searchsorted(calib, value, "left") + np.searchsorted(calib, value, "right")) / (
        2 * len(calib)
    )
    priority = (1 - p.blend) * pct + p.blend * (1 - bound)
    if p.mode == "spatial":
        return np.lexsort((d["tie"], -priority))
    check(p.mode == "gate", p.mode)
    delta = bound - p.cut[d["group"]]
    outside = delta >= 0
    return np.lexsort((d["tie"], np.where(outside, delta, -priority), outside))


def build_panels(source, work, selected):
    spec = selected["spec"]
    audit = []
    # Same session-to-fold assignment for all parents irrespective of fit replacements.
    sessions = np.asarray([r["session"] for r in source.rows("GP_cal")])
    hsets = [set(sessions[h]) for h in folds(sessions)]
    for m in PARENTS:
        _, names, data = training(source, work, m, reserve=True, geometry=True)
        tr = data["fit"]
        model = SpatialQualityGP(**selected["params"]).fit(
            matrix(feature_map(tr, names), spec), tr["y"]
        )
        c, a = data["cal"], data["dev"]
        n = len(c["ids"])
        x = np.vstack([matrix(feature_map(d, names), spec) for d in (c, a)])
        pred, cov = model.predict(x, observation=False)
        d = {k: np.r_[c[k], a[k]] for k in ("ids", "period", "session", "group", "critical")}
        check(n == 1000 and len(set(d["ids"])) == 3800, m)
        for i, hset in enumerate(hsets):
            hold = np.flatnonzero(np.isin(d["session"], list(hset)))
            train = np.flatnonzero(~np.isin(d["session"][:n], list(hset)))
            check(not set(d["session"][hold]) & set(d["session"][train]), m)
            ref = dict(mean=pred[train], cov=cov[train])
            part = dict(
                mean=pred[hold],
                cov=cov[hold],
                group=d["group"][hold],
                tie=d["ids"][hold].argsort().argsort(),
            )
            pools = [np.flatnonzero(d["period"][hold] == k) for k in PERIODS]
            u = min(len(a) // j for a, j in zip(pools, (8, 1, 1)))
            rng = np.random.default_rng(20261219 + i)
            panels = np.stack(
                [
                    np.concatenate(
                        [rng.choice(a, j * u, replace=False) for j, a in zip((8, 1, 1), pools)]
                    )
                    for _ in range(REPS)
                ]
            )
            crit = d["critical"][hold]
            PANELS.append((m, part, ref, panels, crit))
            audit.append(
                dict(
                    parent=m,
                    fold=i,
                    cal=len(train),
                    hold=len(hold),
                    sessions=len(hset),
                    panel=10 * u,
                    day=8 * u,
                    transition=u,
                    night=u,
                    critical=crit.sum(),
                    panel_mean_critical=crit[panels].sum(1).mean(),
                )
            )
    return audit


def assess(p):
    hits = np.zeros((len(PARENTS), len(BUDGETS)))
    full = np.zeros(len(PARENTS))
    for m, d, ref, panel, crit in PANELS:
        j = PARENTS.index(m)
        order = order_by_policy(d, ref, p)
        pos = np.empty_like(order)
        pos[order] = np.arange(len(pos))
        ranked = np.take_along_axis(panel, np.argsort(pos[panel], axis=1), axis=1)
        cum = np.cumsum(crit[ranked], axis=1)
        hits[j] += cum[:, panel.shape[1] * np.array(BUDGETS) // 100 - 1].mean(0)
        full[j] += crit[order[: len(order) // 5]].sum()
    return dict(
        **asdict(p),
        **{f"hits{b}": hits[:, i].sum() for i, b in enumerate(BUDGETS)},
        full20=full.sum(),
        **dict(zip(PARENTS, hits[:, -1])),
    )


def sortkey(row):
    size = sum(row[k] != v for k, v in asdict(DEFAULT).items())
    return (-round(row["hits20"], 8), -row["full20"], size)


def policy(row):
    return Policy(**{k: row[k] for k in asdict(DEFAULT)})


def groups():
    return {
        "control": [DEFAULT, IOU, SPATIAL],
        "threshold": [
            Policy(center=c, gap=g)
            for c, g in product(
                (0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9), (-0.1, 0.0, 0.05, 0.1, 0.15)
            )
            if c + abs(g) <= 1
        ],
        "weights": [
            Policy(far=f, off=o)
            for f, o in product((0.0, 0.1, 0.25, 0.5, 1.0), (0.0, 0.25, 0.5, 1.0, 2.0))
        ],
        "uncertainty": [Policy(lower=a, bonus=b) for a, b in product((0.0, 0.5, 1.0, 2.0), repeat=2)],
        "mixture": [
            Policy(blend=b, mode=m)
            for b, m in product((0.0, 0.25, 0.5, 0.75, 0.9), ("gate", "spatial"))
        ],
    }


def development(source, work, args):
    r = args.report
    selected = read(r / "model.json")["selected"]
    np.testing.assert_array_equal(DEFAULT.weights, W)
    np.testing.assert_array_equal(DEFAULT.cut, CUT)
    csv_out(r / "panels.csv", build_panels(source, work, selected))
    groups_ = groups()
    rows = {p: assess(p) for p in dict.fromkeys(p for g in groups_.values() for p in g)}
    winners = {}
    for name, group in groups_.items():
        winners[name] = sorted(group, key=lambda p: sortkey(rows[p]))[:3]
    # Combine three leading settings per family plus the unmodified reference.
    options = [
        list(dict.fromkeys([DEFAULT] + winners[g]))
        for g in ("threshold", "weights", "uncertainty", "mixture")
    ]
    combined = []
    for t, w, u, b in product(*options):
        combined.append(
            replace(
                t if b.mode == "gate" else DEFAULT,
                far=w.far,
                off=w.off,
                lower=u.lower,
                bonus=u.bonus,
                mode=b.mode,
                blend=b.blend,
            )
        )
    jobs = [p for p in dict.fromkeys(combined) if p not in rows]
    rows.update(zip(jobs, run_pool(assess, jobs, args.workers)))
    board = sorted(rows.values(), key=sortkey)
    best = policy(board[0])
    trials = {name: asdict(v[0]) for name, v in winners.items() if name != "control"}
    tests = dict(
        stage2=asdict(DEFAULT),
        iou_only=asdict(IOU),
        spatial_only=asdict(SPATIAL),
        **trials,
        stage3=asdict(best),
    )
    csv_out(
        r / "policies.csv",
        [
            dict(
                groups=" ".join(g for g, v in groups_.items() if policy(row) in v) or "combined", **row
            )
            for row in board
        ],
    )
    save_json(
        r / "policy.json",
        dict(
            model=sha(r / "model.json"),
            variants=tests,
            budgets=BUDGETS,
            primary=20,
            count=len(board),
            selected_cutoffs=best.cut.tolist(),
        ),
    )
    print("default", rows[DEFAULT], "chosen", board[0])


if __name__ == "__main__":
    development(*cli(__doc__))
