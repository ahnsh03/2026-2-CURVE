"""Score the sealed lists. No changes to predictions or methods at this stage."""

import time
from collections import defaultdict

import numpy as np
from bddio import A, C, D, check, read, readrows, rows, save, seal, sha, verify
from role_plan import NEW, SEEDS, TESTS, H
from role_rank import DIRECT, FITTED, RANKED, encode
from role_truth import KEYS
from scipy.stats import spearmanr


def num(a, b):
    return float(a / b) if b else np.nan


def trials(method):
    return (0,) if method in DIRECT or method == "random" else SEEDS


def table(split):
    with np.load(H / f"{split}_scores.npz") as z:
        return dict(z)


def open_truth(split, z):
    # Compute TP/FP/FN by population count and compare the prior val reference.
    path = H / "truth.npz" if split == NEW else D / "val_labels.npz"
    with np.load(path) as x:
        np.testing.assert_array_equal(z["ids"], x["ids"])
        gt = x["lane"]
    reg = verify(H / "features" / (split + ".done"))["sha256"]
    bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
        1, dtype=np.uint8
    )

    def count(a):
        return bits[a].sum(1, dtype=np.int64)

    tp, g, p = [], [], []
    j = 0
    for f in reg:
        from bddio import R

        with np.load(R / f) as v:
            x = v["masks"]
            end = j + len(x)
            np.testing.assert_array_equal(z["ids"][j:end], v["ids"])
            y = gt[j:end]
            tp.append(count(x & y))
            p.append(count(x))
            g.append(count(y))
            j = end
    tp, p, g = map(np.concatenate, (tp, p, g))
    np.testing.assert_array_equal(p, z["area"])
    u = p + g - tp
    iou = np.divide(tp, u, out=np.full(len(tp), np.nan), where=u > 0)
    stats = dict(
        ids=z["ids"], tp=tp, fp=p - tp, fn=g - tp, gt=g, pred=p, iou=iou, low=iou < 0.25
    )
    if split == "val":
        f = A / "bdd_truth.npz"
        check(
            sha(f)
            == read(C / "bdd_evaluated.done")["sha256"]["06_analysis/bdd_truth.npz"],
            "wrong previous scores",
        )
        with np.load(f) as old:
            for k, x in stats.items():
                np.testing.assert_array_equal(x, old[k])
    return stats


def quality(t, v):
    valid = np.isfinite(t)
    err = (v - t)[valid]
    rho = spearmanr(t[valid], v[valid]).statistic if np.ptp(v[valid]) > 0 else np.nan
    return dict(
        mae=np.abs(err).mean(),
        bias=err.mean(),
        rmse=np.sqrt((err**2).mean()),
        within_010=(abs(err) <= 0.1).mean(),
        p90=np.quantile(abs(err), 0.9),
        spearman=rho,
    )


def summarize(split, z, y):
    ids = z["ids"]
    t, low = y["iou"], y["low"]
    n = len(t)
    tags = readrows(H / "metadata.csv" if split == NEW else D / "val_meta.csv")
    np.testing.assert_array_equal(ids, [u["id"] for u in tags])
    strata = {}
    for key in KEYS:
        a = np.array([r[key] for r in tags])
        for category in np.unique(a):
            strata[(key, category)] = a == category
    strata["predicted_lane", "absent"] = y["pred"] == 0
    strata["predicted_lane", "present"] = y["pred"] > 0
    strata["confidence", "upper_quartile"] = z["high"]
    strata["confidence", "remainder"] = ~z["high"]
    present = np.isfinite(t)
    empty = ~present
    check((empty == (y["gt"] + y["pred"] == 0)).all(), "bad empty rule")
    b = n // 5
    scope = z["high"]
    k = scope.sum() // 5
    ledger = dict(
        id=ids,
        **{key: [q[key] for q in tags] for key in KEYS},
        **{f: y[f] for f in ("tp", "fp", "fn", "gt", "pred", "iou", "low")},
        high=scope,
    )
    scores, groups, high = [], [], []
    for method in ["random", "median", *RANKED]:
        for seed in trials(method):
            name = encode(method, seed)
            israndom = method == "random"
            isreg = method in FITTED or method == "median"
            value = z[name] if isreg else None
            if isreg:
                ledger[name] = value
            base = dict(
                split=split,
                method=method,
                seed=seed,
                n=n,
                valid=int(present.sum()),
                low=int(low.sum()),
            )
            q = (
                quality(t, value)
                if isreg
                else {
                    key: np.nan
                    for key in ["mae", "bias", "rmse", "within_010", "p90", "spearman"]
                }
            )
            if method == "median":
                scores.append(
                    dict(
                        **base,
                        **q,
                        budget=0,
                        hits=np.nan,
                        precision=np.nan,
                        recall=np.nan,
                        lift=np.nan,
                        selected_empty=np.nan,
                        selected_pred_zero=np.nan,
                    )
                )
                continue
            if israndom:
                sel = np.full(n, b / n)
                hsel = scope * (k / scope.sum())
            else:
                rank = z["rank_" + name]
                np.testing.assert_array_equal(
                    np.argsort(rank), np.lexsort((ids, z[name]))
                )
                sel = (rank <= b).astype(float)
                ledger["rank_" + name] = rank
                hsel = np.zeros(n, float)
                within = np.flatnonzero(scope)
                hsel[within[np.argsort(rank[within])[:k]]] = 1
            check(np.isclose(sel.sum(), b) and np.isclose(hsel.sum(), k), "budget")
            ok = sel @ low
            scores.append(
                dict(
                    **base,
                    **q,
                    budget=b,
                    hits=ok,
                    precision=ok / b,
                    recall=ok / low.sum(),
                    lift=ok / b / low.mean(),
                    selected_empty=sel @ empty,
                    selected_pred_zero=sel @ (y["pred"] == 0),
                )
            )
            hh = hsel @ low
            high.append(
                dict(
                    split=split,
                    method=method,
                    seed=seed,
                    n=scope.sum(),
                    low=low[scope].sum(),
                    prevalence=low[scope].mean(),
                    cutoff=z["confidence"][scope].min(),
                    from_full_budget=sel @ scope,
                    from_full_hits=sel @ (low & scope),
                    budget=k,
                    hits=hh,
                    precision=hh / k,
                    recall=num(hh, low[scope].sum()),
                    mae=np.nanmean(abs(value[scope] - t[scope])) if isreg else np.nan,
                )
            )
            for (field, cat), ix in strata.items():
                a = ix & present
                total = ix.sum()
                chosen = sel @ ix
                hits = sel @ (ix & low)
                losses = low[ix].sum()
                groups.append(
                    dict(
                        split=split,
                        field=field,
                        category=cat,
                        method=method,
                        seed=seed,
                        n=total,
                        valid=a.sum(),
                        true_iou=t[a].mean() if a.any() else np.nan,
                        mae=abs(value[a] - t[a]).mean()
                        if isreg and a.any()
                        else np.nan,
                        low=losses,
                        prevalence=losses / total,
                        selected=chosen,
                        selection_rate=chosen / total,
                        hits=hits,
                        precision=num(hits, chosen),
                        recall=num(hits, losses),
                    )
                )
    path = H / f"{split}_ledger.csv"
    rows(path, ({k: a[j] for k, a in ledger.items()} for j in range(n)))
    return scores, groups, high


def average(records, keys):
    grouped = defaultdict(list)
    for d in records:
        grouped[tuple(d[k] for k in keys)].append(d)

    def agg(x):
        return np.nanmean(x) if np.isfinite(x).any() else np.nan

    for ids, values in grouped.items():
        yield dict(
            zip(keys, ids),
            seeds=len(values),
            **{
                name: agg([t[name] for t in values])
                for name in values[0]
                if name not in (*keys, "seed")
            },
        )


def main():
    if (H / "evaluated.done").exists():
        verify(H / "evaluated.done")
        return
    verify(H / "truth.done")
    verify(H / "rank.done")
    files = [H / "truth.done"]
    totals, groups, high = [], [], []
    for split in TESTS:
        z = table(split)
        y = open_truth(split, z)
        print(
            split,
            len(y["ids"]),
            np.isfinite(y["iou"]).sum(),
            y["low"].sum(),
            np.nanmean(y["iou"]),
            flush=True,
        )
        s, g, h = summarize(split, z, y)
        totals.extend(s)
        groups.extend(g)
        high.extend(h)
        p = H / f"{split}_counts.npz"
        save(p, **y)
        files.extend([p, H / f"{split}_ledger.csv"])
    for name, items, keys in [
        ("comparison", totals, ("split", "method")),
        ("environments", groups, ("split", "field", "category", "method")),
        ("high_confidence", high, ("split", "method")),
    ]:
        path = H / f"{name}.csv"
        per = H / f"{name}_seeds.csv"
        rows(per, items)
        rows(path, average(items, keys))
        files.extend([path, per])
    seal(H / "evaluated.done", files, unix=time.time())


if __name__ == "__main__":
    main()
