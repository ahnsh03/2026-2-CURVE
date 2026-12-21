"""Predefined input families for BDD, with and without the drivable-area output."""

import time
from collections import defaultdict
from pathlib import Path
import numpy as np
from bddio import R, check, digest, read, readrows, rows, seal, sha, verify, write
from review_blocks import DETECTORS, FOLDS, REPEAT, V, rotation_data, slices
from review_gp import infer, regress
from review_inputs import case_data, load
from review_plan import Q, SEEDS
from review_robust import stats
from review_spatial import L, subset
from source_protocol import SRC

OUT = R / "27_features"
GROUPS = {
    "prediction_7": [3, 4, 11, 12, 13, 14, 17],
    "no_drive_15": [i for i in range(18) if i not in (10, 15, 16)],
    "full_18": list(range(18)),
}
DESIGN = dict(
    status="Final exploratory ablation on the previously used images. Never mix it with the first evaluation.",
    hypothesis="Are the measured gains on actual road photos tied to a specific auxiliary head? Use only the 3 nested information sets. Do not select a new deployment default by validation scores.",
    groups=GROUPS,
    columns="Zero-based in 14_review. Prediction-only comprises predicted lane area, soft overlap, has-prediction, log soft mass, peak probability, mass in 0.2-0.8, and entropy. The 15-feature group includes image and line properties but omits N, road fraction and paint-on-road. The last group includes the three road-related measures. The fixed lane network still computes both heads.",
    targets="Fit the same exact kernel GP separately for numeric IoU, low IoU <0.25, and the one-pixel spatial proxy. Discard undefined pairs from numeric fit, retain for review. 20% budget with ID tie break.",
    cost="Same 1400 examples per trial. Repeat across 100 matched val splits, 3 draws. Also show the three original splits with original seeds and U full train-to-val study for comparison. No new holdout.",
    comparison="Report paired change from prediction_7 to no_drive_15 and from no_drive_15 to full_18. Check all full_18 low-IoU ranks against existing results.",
)


def setup():
    OUT.mkdir(exist_ok=True)
    (OUT / "rotations").mkdir(exist_ok=True)
    if (OUT / "plan.done").exists():
        verify(OUT / "plan.done")
        check(read(OUT / "design.json") == DESIGN, "changed design")
        return
    sources = [
        SRC / "eval.done",
        Q / "verify.done",
        V / "blocks.done",
        L / "repeat" / "summary.done",
    ]
    for marker in sources:
        verify(marker)
    write(OUT / "design.json", DESIGN)
    seal(OUT / "plan.done", [OUT / "design.json", *sources], unix=time.time())


def rank(x, y, spatial, xv, ids, expected):
    out = {}
    for name, col in GROUPS.items():
        fit = x[:, col].copy()
        query = xv[:, col].copy()

        def estimate(v, fit=fit, query=query):
            return infer(regress(fit, v, fit.shape[1]), query)

        mu = estimate(y).clip(0, 1)
        low = -estimate((y < 0.25).astype(float))
        proxy = -estimate(spatial.astype(float))
        a = np.lexsort((ids, low))[: len(ids) // 5]
        b = np.lexsort((ids, proxy))[: len(ids) // 5]
        if name == "full_18":
            check(
                digest(a.astype("<i4").tobytes()) == expected,
                "different full_18 review list",
            )
        out[name] = (mu, a, b)
    return out


def assess(predictions, y, spatial, misses):
    low = y < 0.25
    for name, (mu, a, b) in predictions.items():
        check(len(a) == len(b) == len(y) // 5, "budget")
        yield dict(
            family=name,
            mae=np.nanmean(abs(mu - y)),
            precision=low[a].mean(),
            recall=low[a].sum() / low.sum(),
            miss_recall=misses[a].sum() / misses.sum(),
            spatial_precision=spatial[b].mean(),
            spatial_recall=spatial[b].sum() / spatial.sum(),
            low_order=digest(a.astype("<i4").tobytes()),
            spatial_order=digest(b.astype("<i4").tobytes()),
        )


def trials(index, seed, x, y, sp, miss, ev, test, expected):
    draws = rank(x[index], y[index], sp[index], x[ev], test, expected)
    return [dict(seed=seed, **item) for item in assess(draws, y[ev], sp[ev], miss[ev])]


def fixed():
    marker = OUT / "fixed.done"
    if marker.exists():
        verify(marker)
        return
    full = load(SRC / "source.npz")
    val = load(L / "val.npz")
    out = []
    for case in ("public_val", "b0_val", "b0_fresh", "public_full", "b0_full"):
        m = case.split("_")[0]
        if case.endswith("full"):
            ids, x, y, sp = [
                full[k] for k in ("ids", m + "_x", m + "_iou", m + "_event")
            ]
            with np.load(Q / "val_inputs.npz") as z:
                test, xv = z["ids"], z["x_" + m]
            observed = {k: val[m + "_" + k] for k in ("pred", "gt", "iou", "event")}
            np.testing.assert_array_equal(test, val["ids"])
        else:
            ids, x, y, test, xv = case_data(case)
            aid, f = subset(case, True)
            np.testing.assert_array_equal(aid, ids)
            sp = f["event"]
            eid, observed = subset(case, False)
            np.testing.assert_array_equal(test, eid)
        for seed in SEEDS:
            ix = np.random.default_rng(seed).permutation(len(ids))[:1400]
            if case.endswith("full"):
                f = load(SRC / "rankings" / f"{seed}.npz")
                prev = f[m + "_gp18_event"]
            else:
                f = load(Q / f"{case}_scores.npz")
                prev = f["rank_gp18_event_" + str(seed)]
            np.testing.assert_array_equal(f["ids"], test)
            ref = digest(np.argsort(prev)[: len(test) // 5].astype("<i4").tobytes())
            results = rank(x[ix], y[ix], sp[ix], xv, test, ref)
            misses = (observed["pred"] == 0) & (observed["gt"] > 0)
            for row in assess(results, observed["iou"], observed["event"], misses):
                out.append(dict(case=case, seed=seed, **row))
        print(case, time.strftime("%H:%M:%S"), flush=True)
    rows(OUT / "fixed.csv", out)
    seal(marker, [OUT / "fixed.csv", OUT / "plan.done"], unix=time.time())


def summarize():
    if (OUT / "summary.done").exists():
        verify(OUT / "summary.done")
        return
    markers = []
    result, changes = defaultdict(list), defaultdict(list)
    for i in range(FOLDS * REPEAT):
        file = OUT / "rotations" / f"{i:03d}.csv"
        verify(file.with_suffix(".done"))
        markers.append(file.with_suffix(".done"))
        trial = defaultdict(dict)
        for r in readrows(file):
            trial[r["detector"], r["seed"]][r["family"]] = r
        check(len(trial) == 6, "missing cells")
        for (m, _), models in trial.items():
            for k in (
                "mae",
                "precision",
                "recall",
                "miss_recall",
                "spatial_precision",
                "spatial_recall",
            ):
                for name, item in models.items():
                    result[m, name, k].append(float(item[k]))
                for a, b in (
                    ("no_drive_15", "prediction_7"),
                    ("full_18", "no_drive_15"),
                ):
                    changes[m, a, b, k].append(
                        float(models[a][k]) - float(models[b][k])
                    )
    rows(OUT / "summary.csv", stats(result, ("detector", "family", "metric")))
    rows(OUT / "paired.csv", stats(changes, ("detector", "a", "b", "metric")))
    seal(
        OUT / "summary.done",
        [OUT / "fixed.done", OUT / "summary.csv", OUT / "paired.csv", *markers],
        full_check=615,
        unix=time.time(),
    )


def main():
    setup()
    fixed()
    z, data = rotation_data()
    fact = load(L / "val.npz")
    np.testing.assert_array_equal(fact["ids"], z["ids"])
    start = time.time()
    for i in range(FOLDS * REPEAT):
        dst = OUT / "rotations" / f"{i:03d}.csv"
        marker = dst.with_suffix(".done")
        if marker.exists():
            check(verify(marker)["code"] == sha(Path(__file__)), "changed program")
            continue
        tr, ev = slices(z, *divmod(i, FOLDS))
        source = V / "rotations" / dst.name
        verify(source.with_suffix(".done"))
        ref = {
            (r["detector"], int(r["seed"])): r["selected_idx_digest"]
            for r in readrows(source)
            if r["method"] == "gp18_event"
            and r["labels"] == "1400"
            and r["acquisition"] == "random"
        }
        results = []
        for m in DETECTORS:
            x, y = data[m]
            sp = fact[m + "_event"]
            misses = (fact[m + "_pred"] == 0) & (fact[m + "_gt"] > 0)
            for s in SEEDS:
                ix = tr[np.random.default_rng(s).permutation(len(tr))[:1400]]
                result = trials(ix, s, x, y, sp, misses, ev, z["ids"][ev], ref[m, s])
                results.extend(dict(detector=m, **item) for item in result)
        rows(dst, results)
        seal(marker, [dst], code=sha(Path(__file__)), unix=time.time())
        print(
            i + 1, round(time.time() - start, 1), time.strftime("%H:%M:%S"), flush=True
        )
    summarize()


if __name__ == "__main__":
    main()
