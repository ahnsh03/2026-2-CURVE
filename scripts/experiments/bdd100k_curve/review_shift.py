"""Paired real-image calibration shifts, using camera attributes only on the calibration side.
Test tags enter only after freezing global ranks and for post-selection stratification.
"""

import os
import time
from pathlib import Path

import numpy as np
from bddio import D, R, check, digest, read, readrows, rows, seal, sha, verify, write
from review_blocks import DETECTORS, FOLDS, REPEAT, V, rotation_data, slices
from review_gp import infer, iso, regress
from review_guard import floor_score, guard
from review_plan import SEEDS, THRESHOLD
from role_rank import order

X = R / "18_shift"
DESIGN = dict(
    scope="Exploratory matched study of target environment representation in GP calibration. Same previously used val 10000, grouped rotations of study 15. No detector change or test tags in predictors.",
    models=list(DETECTORS),
    draws=list(SEEDS),
    layouts=REPEAT,
    rotations=FOLDS,
    calibration="700 for every arm. Uniform, 700 daytime, 650 of the same daytime + 50 night; 700 clear/overcast/partly cloudy, 650 of the same dry + 50 rainy or snowy. Evaluate dawn/dusk separately. Unknown tags remain in evaluation. Tags are BDD det_20 image attributes.",
    methods="GP11 for numeric IoU. GP18-event and confidence with 90% mass rule, unprotected confidence, unprotected GP11. Isotonic confidence for numeric comparison. All test rankings fixed globally at 20% before joining attributes.",
    contrasts="Night MAE and recall replacing 50 day images. Rain+snow MAE and recall replacing 50 dry. Include daylight/dry cost, global outcomes and complete misses. Same image pools, equal training and review budgets. No weather threshold.",
    interpretation="Targeted calibration uses recorded tags at training only. Same previously seen images reused. Summaries across rotations quantify stability, not uncertainty from new drives.",
)


def design():
    X.mkdir(exist_ok=True)
    (X / "rotations").mkdir(exist_ok=True)
    if (X / "plan.done").exists():
        verify(X / "plan.done")
        check(read(X / "design.json") == DESIGN, "protocol changed")
        return
    write(X / "design.json", DESIGN)
    seal(
        X / "plan.done",
        [X / "design.json", V / "plan.done", D / "val_meta.csv"],
        unix=time.time(),
    )


def environments(ids):
    meta = readrows(D / "val_meta.csv")
    np.testing.assert_array_equal(ids, [v["id"] for v in meta])
    hour = np.array([v["timeofday"] for v in meta])
    wx = np.array([v["weather"] for v in meta])
    return dict(
        all=np.ones(len(ids), bool),
        day=hour == "daytime",
        night=hour == "night",
        twilight=hour == "dawn/dusk",
        dry=np.isin(wx, ["clear", "overcast", "partly cloudy"]),
        wet=np.isin(wx, ["rainy", "snowy"]),
        rainy=wx == "rainy",
        snowy=wx == "snowy",
        rain_night=(hour == "night") & (wx == "rainy"),
    )


def selection(tr, env, seed):
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(tr)
    subsets = {k: shuffled[v[shuffled]] for k, v in env.items()}
    out = dict(
        mixed=shuffled[:700],
        day=subsets["day"][:700],
        day_plus=np.r_[subsets["day"][:650], subsets["night"][:50]],
        dry=subsets["dry"][:700],
        dry_plus=np.r_[subsets["dry"][:650], subsets["wet"][:50]],
    )
    for p in out.values():
        check(len(p) == len(np.unique(p)) == 700 and np.isin(p, tr).all(), "bad sample")
    return out


def score(x, y, xv, ids):
    a = regress(x, y, 11)
    b = regress(x, (y < THRESHOLD).astype(float), 18)
    f = iso(x, y)
    cut = floor_score(x[(x[:, 11] == 0) & np.isfinite(y), 12])
    empty = xv[:, 11] == 0
    keep = empty & (xv[:, 12] >= cut)
    pred = infer(a, xv).clip(0, 1)
    event = -infer(b, xv)
    base = xv[:, 4]
    ranks = {
        "confidence": order(base, ids),
        "gp11": order(pred, ids),
        "mass": guard(base, ids, empty, keep),
        "gp18_mass": guard(event, ids, empty, keep),
    }
    return pred, np.interp(base, f["xs"], f["ys"]), ranks


def report(y, x, ids, env, output):
    low = y < THRESHOLD
    miss = (x[:, 11] == 0) & low
    b = len(y) // 5
    pred, iso_score, ranks = output
    flags = {m: r <= b for m, r in ranks.items()}
    for m, v in flags.items():
        check(v.sum() == b, "budget")
    h = digest(np.stack(list(flags.values())).tobytes())
    for group, subset in env.items():
        valid = subset & np.isfinite(y)
        err = pred[valid] - y[valid]
        row = dict(
            group=group,
            n=subset.sum(),
            low=low[subset].sum(),
            missing=miss[subset].sum(),
            mae=np.abs(err).mean(),
            bias=err.mean(),
            iso_mae=np.abs(iso_score[valid] - y[valid]).mean(),
            rank_hash=h,
        )
        for m, v in flags.items():
            k = (v & subset).sum()
            t = (low & subset & v).sum()
            u = (miss & subset & v).sum()
            row.update(
                {
                    m + "_count": k,
                    m + "_hits": t,
                    m + "_miss_hits": u,
                    m + "_precision": t / k if k else np.nan,
                    m + "_recall": t / row["low"] if row["low"] else np.nan,
                    m + "_full_miss_recall": u / row["missing"]
                    if row["missing"]
                    else np.nan,
                }
            )
        yield row


def main():
    design()
    z, features = rotation_data()
    env = environments(z["ids"])
    markers = []
    start = time.time()
    for i in range(REPEAT * FOLDS):
        output = X / "rotations" / f"{i:03d}.csv"
        marker = output.with_suffix(".done")
        if marker.exists():
            check(verify(marker)["code"] == sha(Path(__file__)), "source drift")
            markers.append(marker)
            continue
        if time.time() > float(os.environ.get("BDD_SHIFT_END", "inf")):
            break
        tr, ev = slices(z, i // FOLDS, i % FOLDS)
        test = z["ids"][ev]
        record = []
        for seed in SEEDS:
            for policy, p in selection(tr, env, seed).items():
                for name in DETECTORS:
                    x, y = features[name]
                    out = score(x[p], y[p], x[ev], test)
                    for stats in report(
                        y[ev], x[ev], test, {k: v[ev] for k, v in env.items()}, out
                    ):
                        record.append(
                            dict(
                                detector=name,
                                seed=seed,
                                policy=policy,
                                ids_digest=digest(p.astype("<i4").tobytes()),
                                **stats,
                            )
                        )
        rows(output, record)
        seal(marker, [output], unix=time.time(), code=sha(Path(__file__)))
        markers.append(marker)
        print(
            i + 1, round(time.time() - start, 1), time.strftime("%H:%M:%S"), flush=True
        )
    if len(markers) == REPEAT * FOLDS and not (X / "shift.done").exists():
        seal(X / "shift.done", markers + [X / "plan.done"], unix=time.time())


if __name__ == "__main__":
    main()
