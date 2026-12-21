"""Join independently frozen full-validation rankings and recheck the original GP11 scores."""

import time
from collections import defaultdict

import numpy as np
from bddio import check, readrows, rows, seal, verify
from medium_plan import U
from review_blocks import V
from review_inputs import load
from review_paired import ranked_hits, REPS
from review_plan import SEEDS
from review_robust import stats
from review_spatial import L
from role_eval import average
from source_rank import DRAWS, DETS, METHODS
from source_protocol import SRC


def truth(m):
    verify(L / "val.done")
    verify(V / "plan.done")
    ids = load(V / "layouts.npz")
    f = load(L / "val.npz")
    np.testing.assert_array_equal(ids["ids"], f["ids"])
    return ids, {k[len(m) + 1 :]: v for k, v in f.items() if k.startswith(m + "_")}


def results(y, r):
    low = y["low"]
    event = y["event"]
    miss = (y["pred"] == 0) & (y["gt"] > 0)
    blank = (y["pred"] == 0) & (y["gt"] == 0)
    expected = r is None
    took = np.full(len(low), 0.20) if expected else (r <= 2000).astype(float)
    check(np.isclose(took.sum(), 2000), "review budget")
    hits = low @ took
    sp = event @ took
    return dict(
        n=len(took),
        low=low.sum(),
        spatial=event.sum(),
        miss=miss.sum(),
        selected=2000,
        hits=hits,
        precision=hits / 2000,
        recall=hits / low.sum(),
        lift=hits / 2000 / low.mean(),
        full_recall=(miss @ took) / miss.sum(),
        blank=blank @ took,
        spatial_hits=sp,
        spatial_precision=sp / 2000,
        spatial_recall=sp / event.sum(),
    )


def evaluate():
    raw = []
    repeat = defaultdict(list)
    official = readrows(U / "comparison.csv")
    for m in DETS:
        meta, y = truth(m)
        raw.append(dict(detector=m, method="random", seed=0, **results(y, None)))
        for s in DRAWS:
            marker = SRC / "rankings" / f"{s}.done"
            verify(marker)
            z = load(marker.with_suffix(".npz"))
            np.testing.assert_array_equal(z["ids"], meta["ids"])
            check(
                len(set(z["fit"])) == 1400 and not set(z["ids"]) & set(z["fit"]),
                "label reuse",
            )
            for method in METHODS:
                r = z[m + "_" + method]
                check(
                    np.array_equal(np.sort(r), np.arange(1, 10001)), "not a permutation"
                )
                a = results(y, r)
                if s in SEEDS:
                    raw.append(dict(detector=m, method=method, seed=s, **a))
                else:
                    for name in (
                        "precision",
                        "recall",
                        "full_recall",
                        "spatial_precision",
                        "spatial_recall",
                    ):
                        repeat[m, method, name].append(a[name])
    summary = list(average(raw, ("detector", "method")))
    for r in summary:
        if r["method"] in ("confidence", "gp11", "random"):
            name = "gp" if r["method"] == "gp11" else r["method"]
            ref = next(
                v
                for v in official
                if v["split"] == "full"
                and v["scope"] == "all"
                and v["method"] == name
                and v["detector"] == r["detector"]
            )
            for k in ("precision", "hits", "recall", "lift"):
                np.testing.assert_allclose(r[k], float(ref[k]), rtol=0, atol=1e-10)
    rows(SRC / "by_seed.csv", raw)
    rows(SRC / "primary.csv", summary)
    rows(SRC / "sensitivity.csv", stats(repeat, ("detector", "method", "metric")))
    return summary


def bootstrap(m, summary):
    ids, y = truth(m)
    _, group = np.unique(ids["prefix"], return_inverse=True)
    count = group.max() + 1
    rankings = [load(SRC / "rankings" / f"{s}.npz") for s in SEEDS]
    contrasts = {
        "precision": [
            ("gp11", "random"),
            ("gp11", "confidence"),
            ("gp18_event", "gp11"),
            ("gp18_event", "confidence"),
            ("gp18_event", "logit18"),
            ("gp18_event_mass90", "gp18_event"),
            ("gp18_event_mass90", "confidence_mass90"),
        ],
        "spatial_precision": [
            ("gp18_spatial", "random"),
            ("gp18_spatial", "entropy"),
            ("gp18_spatial", "gp11"),
            ("gp18_spatial", "logistic_spatial"),
        ],
    }
    rng = np.random.default_rng(20261221)
    out = []
    expected = {r["method"]: r for r in summary if r["detector"] == m}
    for metric, pairs in contrasts.items():
        ix = {
            method: [np.argsort(z[m + "_" + method]) for z in rankings]
            for method in sorted({n for pair in pairs for n in pair} - {"random"})
        }
        test = y["low" if metric == "precision" else "event"].astype(float)
        rates = defaultdict(list)
        for i in range(0, REPS, 32):
            samples = rng.integers(count, size=(min(32, REPS - i), count))
            w = np.stack([np.bincount(row, minlength=count) for row in samples]).astype(
                np.int32
            )[:, group]
            if not i:
                w = np.vstack((np.ones(len(group), np.int32), w))
            n = w.sum(1, dtype=np.int32)
            k = n // 5
            rates["random"].append(w @ test / n)
            for name, perms in ix.items():
                unique = perms[:1] if name in ("confidence", "entropy") else perms
                rates[name].append(
                    np.mean([ranked_hits(w, p, k, test) / k for p in unique], axis=0)
                )
        full = {key: np.concatenate(arrays) for key, arrays in rates.items()}
        for a, b in pairs:
            d = (full[a] - full[b]) * 100
            np.testing.assert_allclose(
                d[0], 100 * (expected[a][metric] - expected[b][metric]), atol=1e-10
            )
            lo, hi = np.quantile(d[1:], [0.025, 0.975])
            out.append(
                dict(
                    detector=m,
                    target=metric,
                    method=a,
                    reference=b,
                    groups=count,
                    draws=REPS,
                    delta_pp=d[0],
                    lower_pp=lo,
                    upper_pp=hi,
                )
            )
        print("resampling", m, metric, flush=True)
    return out


def main():
    verify(SRC / "rank.done")
    if (SRC / "eval.done").exists():
        verify(SRC / "eval.done")
        return
    summary = evaluate()
    rows(SRC / "paired.csv", [r for m in DETS for r in bootstrap(m, summary)])
    seal(
        SRC / "eval.done",
        [
            SRC / n
            for n in (
                "rank.done",
                "by_seed.csv",
                "primary.csv",
                "paired.csv",
                "sensitivity.csv",
            )
        ]
        + [L / "val.done", V / "plan.done"],
        unix=time.time(),
        ranked=len(DRAWS) * len(METHODS) * len(DETS),
    )


if __name__ == "__main__":
    main()
