"""Paired bootstrap at 20% with identical sampled images and renewed cutoffs in each comparison."""

import time

import numpy as np
from bddio import check, rows, seal, verify
from medium_rank import overlap
from review_inputs import load
from review_plan import CASES, DIRECT, SEEDS, THRESHOLD, Q
from review_rank import key

PAIRS = [
    ("gp18_event", "gp11"),
    ("gp18_event", "confidence"),
    ("gp18_event", "logit18"),
    ("gp11_event", "gp11"),
    ("gp18_event", "gp11_event"),
    ("gp24_event", "gp18_event"),
    ("gp24", "gp11"),
    ("gp11_lcb", "gp11"),
    ("gp11", "confidence"),
    ("gp11", "random"),
    ("gp18_event", "random"),
    ("gp11", "entropy"),
    ("gp18_event", "stability"),
    ("gp11", "isotonic"),
    ("gp24", "isotonic"),
]
REPS = 2000


def ranked_hits(w, ix, k, low):
    p = ix[: 2 * k.max()]
    m = w[:, p]
    if np.any(m.sum(1) < k):
        p = ix
        m = w[:, p]
    cum = m.cumsum(1, dtype=np.int32)
    return np.clip(k[:, None] - cum + m, 0, m) @ low[p]


def sample(ids, y, z, unit):
    rng = np.random.default_rng(20261221)
    methods = sorted({m for pair in PAIRS for m in pair} - {"random"})
    keys = {m: [key(m, s) for s in ((0,) if m in DIRECT else SEEDS)] for m in methods}
    perms = {
        m: [np.argsort(z["rank_" + k]) for k in names] for m, names in keys.items()
    }
    loss_names = ("gp11", "gp24", "isotonic")
    losses = np.stack(
        [
            np.nan_to_num(np.mean([np.abs(z[k] - y) for k in keys[m]], 0))
            for m in loss_names
        ],
        1,
    )
    groups = (
        np.arange(len(ids))
        if unit == "image"
        else np.unique([v.split("-")[0] for v in ids], return_inverse=True)[1]
    )
    g = groups.max() + 1
    low = (y < THRESHOLD).astype(float)
    rates = {m: [] for m in ["random", *methods]}
    errors = []
    for i in range(0, REPS, 32):
        draws = rng.integers(g, size=(min(32, REPS - i), g))
        w = np.stack([np.bincount(x, minlength=g) for x in draws]).astype(np.int32)[
            :, groups
        ]
        if not i:
            w = np.vstack((np.ones(len(ids), np.int32), w))
        n = w.sum(1, dtype=np.int32)
        k = n // 5
        rates["random"].append(w @ low / n)
        errors.append((w @ losses) / (w @ np.isfinite(y))[:, None])
        for m, ixs in perms.items():
            rates[m].append(
                np.mean([ranked_hits(w, ix, k, low) / k for ix in ixs], axis=0)
            )
    return int(g), dict(
        precision_pp={m: 100 * np.concatenate(v) for m, v in rates.items()},
        mae=dict(zip(loss_names, np.concatenate(errors).T)),
    )


def main():
    verify(Q / "eval.done")
    if (Q / "paired.done").exists():
        verify(Q / "paired.done")
        return
    out = []
    for case in CASES:
        z = load(Q / (case + "_scores.npz"))
        y = overlap(load(Q / (case + "_truth.npz"))["t"])
        for unit in ("image", "prefix"):
            groups, stats = sample(z["ids"], y, z, unit)
            for metric, values in stats.items():
                for a, b in PAIRS:
                    if a not in values or b not in values:
                        continue
                    diff = values[a] - values[b]
                    check(len(diff) == REPS + 1, "bootstrap size")
                    lo, hi = np.quantile(diff[1:], [0.025, 0.975])
                    out.append(
                        dict(
                            case=case,
                            unit=unit,
                            groups=groups,
                            metric=metric,
                            a=a,
                            b=b,
                            diff=diff[0],
                            lo=lo,
                            hi=hi,
                            reps=REPS,
                        )
                    )
            print(case, unit, flush=True)
    rows(Q / "paired.csv", out)
    seal(Q / "paired.done", [Q / "eval.done", Q / "paired.csv"], unix=time.time())


if __name__ == "__main__":
    main()
