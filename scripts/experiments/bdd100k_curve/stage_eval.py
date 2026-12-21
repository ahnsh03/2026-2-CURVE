"""Compute the supplementary checkpoint replication without pooling any cohorts."""

import time

import numpy as np
from bddio import check, readrows, rows, save, seal, sha, verify
from role_eval import average, quality
from role_plan import SEEDS
from role_truth import read_lane
from stage_plan import PANEL, STEPS, T, sample
from stage_rank import data

NAMES = ["random", "area", "confidence", "isotonic", "matched", "frozen"]


def pairwise(z, ix, t, step):
    # Resample the same image IDs and reapply a 20% cutoff within each bootstrap.
    n = len(ix)
    b = n // 5
    rng = np.random.default_rng(20261227)
    low = t[ix] < 0.25
    order = {}
    for key in ("confidence", "matched", "frozen", "isotonic"):
        order[key] = [
            np.argsort(z[f"rank_{step}_{key}" + (f"_{s}" if s else "")][ix])
            for s in (SEEDS if key != "confidence" else (0,))
        ]
    counts = {k: [] for k in order}
    loss = {}
    for key in ("matched", "frozen", "isotonic"):
        loss[key] = np.mean(
            [np.abs(z[f"{step}_{key}_{s}"][ix] - t[ix]) for s in SEEDS], axis=0
        )
    diff = {k: [] for k in ("frozen", "isotonic")}
    for j in range(0, 2000, 20):
        w = np.array(
            [np.bincount(v, minlength=n) for v in rng.integers(n, size=(20, n))],
            dtype=np.int32,
        )
        if j == 0:
            w = np.vstack((np.ones(n, dtype=np.int32), w))
        for k in diff:
            delta = loss["matched"] - loss[k]
            diff[k].append((w @ np.nan_to_num(delta)) / (w @ np.isfinite(delta)))
        for k, perseed in order.items():
            parts = []
            for indices in perseed:
                m = w[:, indices]
                taken = np.clip(b - m.cumsum(1, dtype=np.int32) + m, 0, m)
                parts.append(taken @ low[indices] / b)
            counts[k].append(np.mean(parts, axis=0))
    for k in counts:
        if k == "matched":
            continue
        for metric in ["precision_pp", "mae"] if k in diff else ["precision_pp"]:
            vals = (
                (np.concatenate(counts["matched"]) - np.concatenate(counts[k])) * 100
                if metric == "precision_pp"
                else np.concatenate(diff[k])
            )
            lo, hi = np.quantile(vals[1:], [0.025, 0.975])
            yield dict(
                step=step,
                scope="all" if n == len(t) else "high",
                method="matched",
                reference=k,
                metric=metric,
                estimate=vals[0],
                lower=lo,
                upper=hi,
                draws=2000,
            )


def main():
    if (T / "evaluated.done").exists():
        verify(T / "evaluated.done")
        return
    rank = verify(T / "rank.done")
    manifests, _ = sample()
    stored = readrows(T / f"{PANEL}.csv")
    for key in ["id", "sha256"]:
        np.testing.assert_array_equal(
            [v[key] for v in stored], [v[key] for v in manifests]
        )
    with np.load(T / "scores.npz") as f:
        z = dict(f)
    ids = z["ids"]
    np.testing.assert_array_equal(ids, [v["id"] for v in stored])
    source = T / "truth.npz"
    if not source.exists():
        opened = time.time()
        check(opened > rank["unix"], "rank order")
        save(
            source,
            ids=ids,
            lane=read_lane(ids),
            opened=opened,
            rank=sha(T / "rank.done"),
        )
    with np.load(source) as v:
        np.testing.assert_array_equal(v["ids"], ids)
        check(
            float(v["opened"]) > rank["unix"]
            and str(v["rank"]) == sha(T / "rank.done"),
            "GT timing",
        )
        opened = float(v["opened"])
        a = data(PANEL, v["lane"])
    np.testing.assert_array_equal(a["ids"], ids)
    ledger = {k: v for k, v in a.items() if not k.startswith("x")}
    for key, arr in z.items():
        if key != "ids":
            ledger[key] = arr
    rows(
        T / "ledger.csv",
        ({k: v[i] for k, v in ledger.items()} for i in range(len(ids))),
    )
    recs = []
    pairs = []
    for step in STEPS:
        t = a[f"iou{step}"]
        for scope, ix in [
            ("all", np.arange(len(t))),
            ("high", np.flatnonzero(z[f"high_{step}"])),
        ]:
            n = len(ix)
            b = n // 5
            low = t[ix] < 0.25
            print(step, scope, n, np.nanmean(t[ix]), low.sum(), flush=True)
            for m in NAMES:
                for seed in SEEDS if m in ("matched", "frozen", "isotonic") else (0,):
                    key = f"{step}_{m}" + (f"_{seed}" if seed else "")
                    stats = {
                        k: np.nan
                        for k in (
                            "mae",
                            "bias",
                            "rmse",
                            "within_010",
                            "p90",
                            "spearman",
                        )
                    }
                    if seed:
                        stats = quality(t[ix], z[key][ix])
                    if m == "random":
                        hits = b * low.mean()
                        empty = b * (~np.isfinite(t[ix])).mean()
                    else:
                        np.testing.assert_array_equal(
                            np.argsort(z["rank_" + key]), np.lexsort((ids, z[key]))
                        )
                        sel = np.argsort(z["rank_" + key][ix])[:b]
                        hits = low[sel].sum()
                        empty = (~np.isfinite(t[ix][sel])).sum()
                    recs.append(
                        dict(
                            step=step,
                            scope=scope,
                            method=m,
                            seed=seed,
                            n=n,
                            valid=np.isfinite(t[ix]).sum(),
                            low=low.sum(),
                            true_iou=np.nanmean(t[ix]),
                            **stats,
                            budget=b,
                            hits=hits,
                            precision=hits / b,
                            recall=hits / low.sum(),
                            lift=hits / b / low.mean(),
                            selected_empty=empty,
                        )
                    )
            pairs.extend(pairwise(z, ix, t, step))
    rows(T / "comparison_seeds.csv", recs)
    rows(T / "comparison.csv", average(recs, ("step", "scope", "method")))
    rows(T / "intervals.csv", pairs)
    seal(
        T / "evaluated.done",
        [
            T / f
            for f in (
                "rank.done",
                "truth.npz",
                "ledger.csv",
                "comparison_seeds.csv",
                "comparison.csv",
                "intervals.csv",
            )
        ],
        opened=opened,
        unix=time.time(),
    )


if __name__ == "__main__":
    main()
