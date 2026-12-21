"""Acquire additional calibration labels at equal annotation cost, never from target IDs."""

import time
from pathlib import Path

import numpy as np
from bddio import check, save, seal, sha, verify
from review_gp import infer, iso, regress
from review_inputs import case_data
from review_plan import CASES, SEEDS, SIZES, THRESHOLD, Q
from review_rank import cases
from role_gp import NOISE, WIDTH, kernel
from role_rank import order

RULES = ("random", "variance")
ARM = ("gp11", "gp18_event", "isotonic")


def acquire(x, seed, limit=1400, start=50):
    """No labels needed. Greedy GP conditional variances via pivoted Cholesky with observation noise."""
    check(start <= limit <= len(x), "acquisition budget")
    initial = np.random.default_rng(seed).permutation(len(x))[:start]
    x = x[:, :11].astype(float)
    keep = x[initial].var(axis=0) > 0
    a = x[initial][:, keep]
    z = (x[:, keep] - a.mean(axis=0)) / a.std(axis=0) / (WIDTH * np.sqrt(a.shape[1]))
    selected = np.empty(limit, int)
    residual = np.ones(len(x))
    used = np.zeros(len(x), bool)
    # Column j is the covariance with the new observation, conditioned on earlier ones.
    chol = np.empty((limit, len(z)), float)
    for j in range(limit):
        i = initial[j] if j < start else np.argmax(np.where(used, -np.inf, residual))
        check(not used[i], "repeated acquisition")
        selected[j] = i
        used[i] = True
        cov = kernel(z[i : i + 1], z)[0][0]
        if j:
            cov -= chol[:j, i] @ chol[:j]
        chol[j] = cov / np.sqrt(residual[i] + NOISE)
        residual -= chol[j] ** 2
    check(residual.min() > -1e-7, "unstable GP variance")
    return selected


def curve(x, y, q):
    est = regress(x, y, 11)
    event = regress(x, (y < THRESHOLD).astype(float), 18)
    f = iso(x, y)
    return dict(
        gp11=np.clip(infer(est, q), 0.0, 1.0),
        gp18_event=-infer(event, q),
        isotonic=np.interp(q[:, 4], f["xs"], f["ys"]),
    )


def fit_curves(case):
    marker = Q / (case + "_curve.done")
    if marker.exists():
        verify(marker)
        return
    for s in cases(case):
        verify(Q / (s + "_inputs.done"))
    ids, x, y, test, xv = case_data(case)
    out = []
    for seed in SEEDS:
        t = time.time()
        random = np.random.default_rng(seed).permutation(len(ids))[: max(SIZES)]
        var = acquire(x, seed)
        check(np.array_equal(random[:50], var[:50]), "start mismatch")
        dst = Q / f"{case}_curve_{seed}.npz"
        data = dict(ids=test)
        for rule, choice in zip(RULES, (random, var)):
            data[rule + "_ids"] = ids[choice]
            for n in SIZES:
                draw = choice[:n]
                for name, v in curve(x[draw], y[draw], xv).items():
                    k = f"{rule}_{n}_{name}"
                    data[k] = v
                    data["rank_" + k] = order(v, test)
        save(dst, **data)
        out.append(dst)
        print(case, seed, "curve", round(time.time() - t, 2), flush=True)
    seal(marker, out, unix=time.time(), code=sha(Path(__file__)))


if __name__ == "__main__":
    for name in CASES:
        fit_curves(name)
