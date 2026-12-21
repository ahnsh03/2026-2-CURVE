"""Recount compact selections and estimate paired differences conditional on the fits."""

import time
import numpy as np
from bddio import R, check, readrows, rows, seal, verify
from review_blocks import V
from review_compact import CASES, DEST
from review_inputs import load
from review_paired import ranked_hits, REPS
from review_plan import SEEDS
from review_spatial import L, subset
from source_protocol import SRC

A = R / "24_report"
PAIRS = [
    ("gp7_low", "random"),
    ("gp7_low", "confidence"),
    ("gp7_low", "logit7_low"),
    ("gp7_low", "gp18_event"),
    ("gp7_low", "logit18"),
    ("gp7_low_mass90", "gp7_low"),
    ("gp7_low_mass90", "confidence_mass90"),
    ("gp7_low_mass90", "logit7_low_mass90"),
    ("gp7_spatial", "logit7_spatial"),
]


def checks(case):
    m = case.split("_")[0]
    z = load(V / "layouts.npz")
    if case.endswith("_full"):
        test = z["ids"]
        truth = load(L / "val.npz")
        np.testing.assert_array_equal(test, truth["ids"])
        y = {k: truth[m + "_" + k] for k in ("iou", "event", "pred", "gt")}
    else:
        test, y = subset(case, False)
    k = len(test) // 5
    low = y["iou"] < 0.25
    empty = (y["pred"] == 0) & (y["gt"] == 0)
    miss = (y["pred"] == 0) & (y["gt"] > 0)
    base = {r["method"]: r for r in readrows(DEST / "primary.csv") if r["case"] == case}
    orders = {}
    counts = 0
    for seed in SEEDS:
        ref = {
            r["method"]: r
            for r in readrows(DEST / "draws" / f"{seed}.csv")
            if r["case"] == case
        }
        a = load(DEST / f"{case}_{seed}.npz")
        np.testing.assert_array_equal(test, a["ids"])
        check(
            len(set(a["fit"])) == 1400 and set(test).isdisjoint(a["fit"]),
            "fit/test overlap",
        )
        for method, r in ref.items():
            rank = a[method]
            np.testing.assert_array_equal(np.sort(rank), np.arange(1, len(test) + 1))
            ix = rank <= k
            check(
                (ix & low).sum() == int(r["hits"])
                and (ix & empty).sum() == int(r["empty_pairs"]),
                "hit discrepancy",
            )
            np.testing.assert_allclose(
                [(miss & ix).sum() / miss.sum(), y["event"][ix].mean()],
                [float(r["miss_recall"]), float(r["spatial_precision"])],
            )
            if method == "iou_gp7":
                np.testing.assert_allclose(
                    np.nanmean(abs(y["iou"] - a["estimated"])), float(r["mae"])
                )
            orders.setdefault(method, []).append(np.argsort(rank))
            counts += 1
        if case.endswith("_full"):
            original = load(SRC / "rankings" / f"{seed}.npz")
            np.testing.assert_array_equal(a["fit"], original["fit"])
            for method in ("gp18_event", "logit18"):
                orders.setdefault(method, []).append(
                    np.argsort(original[m + "_" + method])
                )
    for method, r in base.items():
        p = np.mean([low[ix[:k]].mean() for ix in orders[method]])
        np.testing.assert_allclose(p, float(r["precision"]), rtol=0, atol=1.0e-12)
    if case.endswith("_full"):
        return counts, paired_estimate(case, z, orders, low, miss, y["event"])
    return counts, []


def paired_estimate(case, z, orders, low, miss, spatial):
    _, group = np.unique(z["prefix"], return_inverse=True)
    n_groups = group.max() + 1
    random = np.random.default_rng(20261222)
    pairs = [("precision", a, b) for a, b in PAIRS if a != "gp7_spatial"]
    pairs += [
        ("spatial_precision", "gp7_spatial", "logit7_spatial"),
        ("miss_recall", "gp7_low_mass90", "gp7_low"),
    ]
    res = {p: [] for p in pairs}
    for start in range(0, REPS, 32):
        draw = random.integers(n_groups, size=(min(32, REPS - start), n_groups))
        w = np.stack([np.bincount(v, minlength=n_groups) for v in draw]).astype(
            np.int32
        )[:, group]
        if start == 0:
            w = np.vstack((np.ones(len(group), np.int32), w))
        n = w.sum(1, dtype=np.int32)
        k = n // 5
        memo = {}

        def metric(t, name):
            if (t, name) in memo:
                return memo[t, name]
            event = {
                "precision": low,
                "spatial_precision": spatial,
                "miss_recall": miss,
            }[t].astype(float)
            den = w @ event if t == "miss_recall" else k
            if name == "random":
                value = w @ event / n
            else:
                value = np.mean(
                    [ranked_hits(w, ix, k, event) / den for ix in orders[name]], axis=0
                )
            memo[t, name] = value
            return value

        for t, a, b in pairs:
            res[t, a, b].append(100 * (metric(t, a) - metric(t, b)))
    out = []
    for (t, a, b), values in res.items():
        all_est = np.concatenate(values)
        lo, hi = np.quantile(all_est[1:], [0.025, 0.975])
        out.append(
            dict(
                case=case,
                metric=t,
                a=a,
                b=b,
                pp=all_est[0],
                lower_pp=lo,
                upper_pp=hi,
                reps=REPS,
                groups=n_groups,
            )
        )
    return out


def main():
    A.mkdir(exist_ok=True)
    sources = [
        DEST / "summary.done",
        SRC / "eval.done",
        V / "plan.done",
        L / "summary.done",
    ]
    for marker in sources:
        verify(marker)
    if (A / "compact.done").exists():
        verify(A / "compact.done")
        return
    total = 0
    table = []
    for case in CASES:
        count, out = checks(case)
        total += count
        table.extend(out)
        print(case, count, flush=True)
    check(total == 135 and len(table) == 20, "missing fit")
    rows(A / "compact_paired.csv", table)
    seal(
        A / "compact.done",
        [*sources, A / "compact_paired.csv"],
        unix=time.time(),
        orders=total,
    )


if __name__ == "__main__":
    main()
