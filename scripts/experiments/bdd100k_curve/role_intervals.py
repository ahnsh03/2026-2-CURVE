"""Paired, budget-preserving ID bootstrap for the already frozen models."""

import numpy as np
from bddio import rows, seal, verify
from role_eval import TESTS, H, encode, table, trials

CONTRASTS = [
    ("group44", "global11"),
    ("role35", "global11"),
    ("relation44", "role35"),
    ("group44", "shared44"),
    ("global11", "isotonic"),
    ("group44", "isotonic"),
    ("global11", "confidence"),
    ("group44", "confidence"),
    ("global11", "confGP"),
    ("ard11", "global11"),
    ("ard44", "group44"),
    ("ard44", "ard11"),
    ("ard44", "isotonic"),
    ("ard44", "confidence"),
    ("ard11", "confidence"),
    ("grid55", "global11"),
    ("pca23", "global11"),
    ("relation44", "global11"),
    ("global11", "random"),
    ("group44", "random"),
    ("ard44", "random"),
]
REPS = 2000


def distribution(z, truth, rng):
    low = truth < 0.25
    n = len(low)
    b = n // 5
    good = np.isfinite(truth)
    estimators = sorted({a for pair in CONTRASTS for a in pair} - {"random"})
    order = {
        m: [np.argsort(z["rank_" + encode(m, s)]) for s in trials(m)]
        for m in estimators
    }
    errs = {
        m: np.nan_to_num(
            np.mean([np.abs(z[encode(m, s)] - truth) for s in trials(m)], axis=0)
        )
        for m in estimators
        if m != "confidence"
    }
    E = np.array(list(errs.values())).T
    res = {m: [] for m in (*estimators, "random")}
    losses = []
    for start in range(0, REPS, 32):
        draws = rng.integers(n, size=(min(32, REPS - start), n))
        count = np.stack([np.bincount(d, minlength=n) for d in draws]).astype(np.int32)
        if start == 0:
            count = np.vstack([np.ones(n, dtype=np.int32), count])
        losses.append((count @ E) / (count @ good)[:, None])
        res["random"].append((count @ low) / n)
        for m in estimators:
            by_seed = []
            for ix in order[m]:
                w = count[:, ix[: 2 * b]].copy()
                if (w.sum(axis=1) < b).any():
                    w = count[:, ix]
                cum = w.cumsum(axis=1, dtype=np.int32)
                taken = np.minimum(w, np.maximum(0, b - cum + w))
                by_seed.append(taken @ low[ix[: w.shape[1]]] / b)
            res[m].append(np.mean(by_seed, axis=0))
    return {
        "mae": dict(zip(errs, np.vstack(losses).T)),
        "precision_pp": {m: 100 * np.concatenate(v) for m, v in res.items()},
    }


def main():
    if (H / "intervals.done").exists():
        verify(H / "intervals.done")
        return
    verify(H / "evaluated.done")
    contrasts = []
    for split in TESTS:
        z = table(split)
        truth = np.load(H / f"{split}_counts.npz")["iou"]
        for name, ix in [("all", np.ones(len(truth), bool)), ("high", z["high"])]:
            local = {k: a[ix] for k, a in z.items()}
            results = distribution(local, truth[ix], np.random.default_rng(20261225))
            for metric, v in results.items():
                for a, b in CONTRASTS:
                    if b not in v:
                        continue
                    d = v[a] - v[b]
                    lo, hi = np.quantile(d[1:], [0.025, 0.975])
                    contrasts.append(
                        dict(
                            split=split,
                            scope=name,
                            metric=metric,
                            method=a,
                            reference=b,
                            estimate=d[0],
                            lower=lo,
                            upper=hi,
                            draws=REPS,
                        )
                    )
            print(split, name, flush=True)
    rows(H / "intervals.csv", contrasts)
    seal(H / "intervals.done", [H / "evaluated.done", H / "intervals.csv"])


if __name__ == "__main__":
    main()
