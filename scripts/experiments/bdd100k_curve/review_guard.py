"""Post hoc safety check on full misses. No GT is used on the candidate side."""

import time
from pathlib import Path

import numpy as np
from bddio import R, check, read, rows, save, seal, sha, verify, write
from medium_rank import overlap
from review_inputs import case_data, load
from review_plan import CASES, SEEDS, THRESHOLD, Q
from review_rank import key
from role_eval import average
from role_rank import order
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

W = R / "16_omissions"
ARM = ("confidence", "gp11", "gp18_event", "logit18")
GUARDS = ("all", "mass90", "conditional90", "none")
SPEC = dict(
    status="Exploratory, motivated by previously inspected 14_review. No independent holdout claim.",
    question="Can we keep almost all complete lane misses while reducing reviews of empty scenes?",
    scope="Same previously locked 3 cohorts, 3 draws, 1400 labels, same 20% review and 0.25 strict IoU. No detector changes. Never use a label or tag as an input for a candidate.",
    unguarded=list(ARM),
    checks="Control extremes select every empty prediction first, or put all at the end. Rank remaining nonempty candidates with the specified underlying method.",
    target="90% nominal complete miss recall (not a guarantee). For empty predictions retain those scoring >= order floor(.10*(n+1)) among n calibration complete misses (1-indexed; accept all if zero). If too many, budget prevails. No weather threshold.",
    mass90="Log total probability mass (column 12 zero-based), one-pass, fixed, all 1400 for threshold.",
    conditional90="Logistic regression C=1 fitted only among empty predictions in first 700 calibration draws; binary label GT presence. Inputs are 18 existing summaries. Threshold from remaining 700 only.",
    comparisons="Report GP18 event and logistic both with and without protection. Include a protected soft-overlap control. Contrast primary mass90 with both controls at same budget. Inspect full miss recall by weather/time.",
    repeat="Reuse predeclared 15_reliability folds as sensitivity, never as new independent samples.",
)


def design():
    W.mkdir(exist_ok=True)
    if (W / "plan.done").exists():
        verify(W / "plan.done")
        check(read(W / "design.json") == SPEC, "policy changed")
        return
    verify(Q / "verify.done")
    write(W / "design.json", SPEC)
    seal(W / "plan.done", [W / "design.json", Q / "verify.done"], unix=time.time())


def floor_score(scores):
    n = len(scores)
    k = (n + 1) // 10
    return np.sort(scores)[k - 1] if k else -np.inf


def rules(x, y, xv):
    empty = x[:, 11] == 0
    missed = empty & np.isfinite(y)
    check(np.all(y[missed] == 0), "nonzero IoU for missing lanes")
    qempty = xv[:, 11] == 0
    cut = floor_score(x[missed, 12])
    fit = np.flatnonzero(empty[:700])
    cal = np.flatnonzero(missed[700:]) + 700
    if len(np.unique(missed[fit])) > 1:
        norm = StandardScaler()
        train = norm.fit_transform(x[fit, :18])
        logit = LogisticRegression(C=1.0, max_iter=500).fit(train, missed[fit])
        check(logit.n_iter_[0] < 500, "convergence")
        value = logit.decision_function(norm.transform(xv[:, :18]))
        tau = (
            floor_score(logit.decision_function(norm.transform(x[cal, :18])))
            if len(cal)
            else -np.inf
        )
    else:
        value = np.zeros(len(xv))
        tau = -np.inf
    return {
        "all": qempty,
        "none": np.zeros(len(qempty), bool),
        "mass90": qempty & (xv[:, 12] >= cut),
        "conditional90": qempty & (value >= tau),
    }, dict(
        miss_n=missed.sum(), conditional_cal=len(cal), mass_cut=cut, conditional_cut=tau
    )


def guard(cost, ids, empty, keep):
    check(not np.any(keep & ~empty), "invalid guard")
    tier = np.where(keep, 0, np.where(empty, 2, 1))
    return np.argsort(np.lexsort((ids, cost, tier))) + 1


def decisions(test, xv, base, ruleset):
    empty = xv[:, 11] == 0
    out = {}
    for m, cost in base.items():
        out[m] = order(cost, test)
        for name, keep in ruleset.items():
            out[m + "_" + name] = guard(cost, test, empty, keep)
    return out


def metrics(y, empty, rank):
    k = len(y) // 5
    low = y < THRESHOLD
    chosen = rank <= k
    check(chosen.sum() == k, "budget")
    miss = empty & low
    hits = (low & chosen).sum()
    return dict(
        precision=hits / k,
        recall=hits / low.sum(),
        hits=hits,
        blank=(chosen & np.isnan(y)).sum(),
        miss_total=miss.sum(),
        miss_hit=(chosen & miss).sum(),
        miss_recall=(chosen & miss).sum() / miss.sum(),
        other_hit=(chosen & low & ~empty).sum(),
        other_recall=(chosen & low & ~empty).sum() / (low & ~empty).sum(),
        budget=k,
    )


def main():
    design()
    if (W / "eval.done").exists():
        verify(W / "eval.done")
        return
    files = []
    cuts = []
    if not (W / "rank.done").exists():
        for case in CASES:
            ids, x, y, test, xv = case_data(case)
            z = load(Q / f"{case}_scores.npz")
            np.testing.assert_array_equal(z["ids"], test)
            for seed in SEEDS:
                pick = np.random.default_rng(seed).permutation(len(x))[:1400]
                ruleset, meta = rules(x[pick], y[pick], xv)
                cuts.append(dict(case=case, seed=seed, **meta))
                cost = {m: z[key(m, seed)] for m in ARM}
                ranks = decisions(test, xv, cost, ruleset)
                file = W / f"{case}_{seed}.npz"
                save(file, ids=test, **ranks)
                files.append(file)
        rows(W / "cuts.csv", cuts)
        seal(
            W / "rank.done",
            files + [W / "cuts.csv", W / "plan.done"],
            unix=time.time(),
            code=sha(Path(__file__)),
        )
    verify(W / "rank.done")
    results, env = [], []
    for case in CASES:
        truth = load(Q / f"{case}_truth.npz")
        y = overlap(truth["t"])
        empty = truth["t"][:, :2].sum(1) == 0
        miss = empty & (y < THRESHOLD)
        for seed in SEEDS:
            z = load(W / f"{case}_{seed}.npz")
            np.testing.assert_array_equal(z.pop("ids"), truth["ids"])
            for m, r in z.items():
                d = dict(case=case, method=m, seed=seed)
                results.append(dict(**d, **metrics(y, empty, r)))
                for tag in ("timeofday", "weather"):
                    for level in np.unique(truth[tag]):
                        g = miss & (truth[tag] == level)
                        if g.sum():
                            env.append(
                                dict(
                                    **d,
                                    tag=tag,
                                    level=level,
                                    misses=g.sum(),
                                    hits=(r[g] <= len(y) // 5).sum(),
                                    miss_recall=(r[g] <= len(y) // 5).mean(),
                                )
                            )
    rows(W / "comparison.csv", average(results, ("case", "method")))
    rows(W / "by_seed.csv", results)
    rows(W / "environments.csv", average(env, ("case", "method", "tag", "level")))
    seal(
        W / "eval.done",
        [
            W / k
            for k in ("comparison.csv", "by_seed.csv", "environments.csv", "rank.done")
        ],
        unix=time.time(),
    )


if __name__ == "__main__":
    main()
