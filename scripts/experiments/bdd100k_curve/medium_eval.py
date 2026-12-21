"""Read full val masks after both rankings are locked. Report fixed-budget comparisons."""

import time
from pathlib import Path

import numpy as np
from bddio import D, check, readrows, rows, save, seal, sha, verify
from medium_plan import MODELS, SEEDS, U
from medium_rank import ground, measure, overlap
from role_eval import average, quality
from role_rank import order


def detection(t, m, label):
    y = overlap(t)
    b = t.reshape(-1, 16, 3).sum(1)
    return dict(
        detector=m,
        gt=label,
        n=len(t),
        defined=np.isfinite(y).sum(),
        batch16=np.nan_to_num(overlap(b)).mean(),
        image_mean=np.nanmean(y),
        pooled=t[:, 0].sum() / t.sum(),
        tp=t[:, 0].sum(),
        fp=t[:, 1].sum(),
        fn=t[:, 2].sum(),
    )


def masks(ids):
    path = U / "truth.npz"
    marker = U / "truth.done"
    if marker.exists():
        verify(marker)
        return
    start = time.time()
    gt = ground(ids, "val")
    pos = np.arange(len(ids))
    truth = measure("val", pos, gt)
    del gt
    with np.load(D / "val_labels.npz") as labels:
        np.testing.assert_array_equal(labels["ids"], ids)
        old = measure("val", pos, labels["lane"])
    save(path, ids=ids, **truth, **{"nearest_" + m: old[m] for m in MODELS})
    rows(
        U / "detection.csv",
        (
            detection(data[m], m, label)
            for m in MODELS
            for label, data in [("linear", truth), ("nearest", old)]
        ),
    )
    seal(marker, [path, U / "detection.csv"], started=start, unix=time.time())
    print((U / "detection.csv").read_text(), flush=True)


def scores(model, split, ix, ids):
    kind = "cal" if split == "cal8k" else "train"
    with np.load(U / f"{kind}_{model}_scores.npz") as f:
        pick = np.arange(len(ix)) if kind == "cal" else ix
        np.testing.assert_array_equal(f["ids"][pick], ids)
        raw = {
            k: f[k][pick] for k in f.files if k != "ids" and not k.startswith("rank_")
        }
        for k in raw:
            np.testing.assert_array_equal(f["rank_" + k], order(f[k], f["ids"]))
    return raw


def ci_draws(y, ranks, mae_delta):
    # Pair methods at the same sampled IDs and recompute the exact budget each draw.
    rng = np.random.default_rng(20261221)
    n = len(y)
    k = n // 5
    valid = np.isfinite(y)
    low = (y < 0.25).astype(float)
    perms = {m: np.argsort(r) for m, r in ranks.items() if not m.startswith("isotonic")}
    results = []
    for _ in range(100):
        draws = rng.integers(n, size=(20, n))
        w = np.array([np.bincount(draw, minlength=n) for draw in draws], np.int32)
        p = {}
        for name, perm in perms.items():
            v = w[:, perm]
            take = np.clip(k - v.cumsum(axis=1, dtype=np.int32) + v, 0, v)
            p[name] = take @ low[perm] / k
        gp = np.mean([p[f"gp_{s}"] for s in SEEDS], axis=0)
        results.append(
            np.column_stack(
                [
                    gp - p["confidence"],
                    gp - w @ low / n,
                    w @ np.nan_to_num(mae_delta) / w[:, valid].sum(1),
                ]
            )
        )
    return np.quantile(np.concatenate(results), [0.025, 0.975], axis=0).T


def evaluate(label, model, scope, y, ids, raw):
    n = len(y)
    k = n // 5
    low = y < 0.25
    common = dict(split=label, detector=model, scope=scope)
    records = []
    ranks = {m: order(v, ids) for m, v in raw.items()}
    for m in ["random", "confidence", "isotonic", "gp"]:
        for seed in SEEDS if m in ("gp", "isotonic") else (0,):
            key = f"{m}_{seed}" if seed else m
            hits = (
                low.mean() * k
                if m == "random"
                else np.count_nonzero(low & (ranks[key] <= k))
            )
            q = (
                quality(y, raw[key])
                if m != "random"
                else {name: np.nan for name in quality(y, raw["confidence"])}
            )
            records.append(
                dict(
                    **common,
                    method=m,
                    seed=seed,
                    n=n,
                    defined=np.isfinite(y).sum(),
                    low=low.sum(),
                    budget=k,
                    hits=hits,
                    precision=hits / k,
                    recall=hits / low.sum(),
                    lift=(hits / k) / low.mean(),
                    **q,
                )
            )
    delta = np.mean(
        [np.abs(raw[f"gp_{s}"] - y) - np.abs(raw[f"isotonic_{s}"] - y) for s in SEEDS],
        axis=0,
    )
    boot = ci_draws(y, ranks, delta)
    p = np.mean([r["precision"] for r in records if r["method"] == "gp"])
    effects = [
        p - next(r["precision"] for r in records if r["method"] == m)
        for m in ("confidence", "random")
    ] + [np.nanmean(delta)]
    intervals = [
        dict(**common, contrast=name, difference=d, lo=lo, hi=hi, draws=2000)
        for name, d, (lo, hi) in zip(
            (
                "precision_gp_minus_confidence",
                "precision_gp_minus_random",
                "mae_gp_minus_isotonic",
            ),
            effects,
            boot,
        )
    ]
    return records, intervals


def main():
    lock = verify(U / "rank.done")
    for k in ("train", "cal"):
        verify(U / (k + ".done"))
    ids = np.array([r["id"] for r in readrows(D / "val.csv")])
    masks(ids)
    check(lock["unix"] < verify(U / "truth.done")["started"], "late ranks")
    if (U / "eval.done").exists():
        verify(U / "eval.done")
        return
    ev = np.flatnonzero([r["role"] == "eval" for r in readrows(U / "partition.csv")])
    results, intervals = [], []
    with np.load(U / "truth.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        for model in MODELS:
            y = overlap(z[model])
            for split, ix in [
                ("full", np.arange(len(ids))),
                ("train8k", ev),
                ("cal8k", ev),
            ]:
                raw = scores(model, split, ix, ids[ix])
                high = order(-raw["confidence"], ids[ix]) <= len(ix) // 4
                for label, mask in [("all", np.ones(len(ix), bool)), ("high", high)]:
                    a, b = evaluate(
                        split,
                        model,
                        label,
                        y[ix][mask],
                        ids[ix][mask],
                        {m: v[mask] for m, v in raw.items()},
                    )
                    results.extend(a)
                    intervals.extend(b)
                print(model, split, flush=True)
    rows(U / "by_seed.csv", results)
    rows(
        U / "comparison.csv", average(results, ("split", "detector", "scope", "method"))
    )
    rows(U / "intervals.csv", intervals)
    seal(
        U / "eval.done",
        [
            U / p
            for p in (
                "by_seed.csv",
                "comparison.csv",
                "intervals.csv",
                "truth.done",
                "rank.done",
            )
        ],
        unix=time.time(),
        code=sha(Path(__file__)),
    )


if __name__ == "__main__":
    main()
