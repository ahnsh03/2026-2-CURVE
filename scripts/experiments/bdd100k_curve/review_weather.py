"""Does the daytime-only acquisition result extend to a different, matched shift?"""

import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from bddio import D, R, check, digest, read, readrows, rows, seal, sha, verify, write
from review_acquisition import K, acquisition
from review_blocks import DETECTORS, FOLDS, REPEAT, rotation_data, slices
from review_gp import infer, regress
from review_plan import SEEDS, THRESHOLD
from review_robust import stats

RAIN = R / "25_weather"
SPEC = dict(
    scope="Post hoc specificity check after 21_acquisition. Same BDD100K val grouped rotations, same labels and masks. No extra tests or fine-tuning of lane detection.",
    sample="Calibration side only. Start with 650 clear/partly cloudy/overcast images. Construct 25 groups each consisting of one rainy/snowy image and nine distinct controls matched on scene, time tag and absolute image luminance gap <=0.04 (0 to 1). Unknown tags and foggy excluded. Pool order randomized. Anonymous features are used to rank the 250 candidates.",
    review="Exactly 50 extra labels. Controls are uniform, lowest GP IoU, darkest, highest latent GP variance and greedy posterior variance. Reference using metadata takes all 25 rainy/snowy plus 25 others. Score global 20% review on 8000 separate photos; weather/time never filter the review list.",
    measures="Count acquired rainy/snowy photos. Compare MAE, low-IoU recall and precision on test photos, all and in wet weather. Report paired exploratory results across repeated calibration draws, not independent observations.",
)


def setup():
    RAIN.mkdir(exist_ok=True)
    (RAIN / "rotations").mkdir(exist_ok=True)
    if (RAIN / "plan.done").exists():
        verify(RAIN / "plan.done")
        check(read(RAIN / "design.json") == SPEC, "protocol drift")
        return
    verify(K / "summary.done")
    write(RAIN / "design.json", SPEC)
    seal(
        RAIN / "plan.done", [RAIN / "design.json", K / "summary.done"], unix=time.time()
    )


def design(tr, seed, luma, wx, scene, hr):
    gen = np.random.default_rng(seed + 2400)
    shuffled = gen.permutation(tr)
    ids = shuffled[(scene[shuffled] != "unknown") & (hr[shuffled] != "unknown")]
    dry = ids[np.isin(wx[ids], ["clear", "partly cloudy", "overcast"])]
    wet = ids[np.isin(wx[ids], ["rainy", "snowy"])]
    check(len(dry) >= 875, "insufficient controls")
    original = dry[:650]
    unused = dry[650:]
    sets = []
    for i in wet:
        gaps = np.abs(luma[unused] - luma[i])
        mask = (scene[unused] == scene[i]) & (hr[unused] == hr[i]) & (gaps <= 0.04)
        if mask.sum() < 9:
            continue
        match = unused[mask][np.argsort(gaps[mask], kind="stable")[:9]]
        sets.append(np.r_[i, match])
        unused = unused[~np.isin(unused, match)]
        if len(sets) == 25:
            break
    check(len(sets) == 25, "insufficient matched sets")
    match = np.stack(sets)
    pool = gen.permutation(match.ravel())
    check(len(np.unique(np.r_[original, pool])) == 900, "matched reuse")
    check(
        (scene[match] == scene[match[:, 0:1]]).all()
        and (hr[match] == hr[match[:, 0:1]]).all(),
        "unmatched",
    )
    gaps = abs(luma[match[:, 0:1]] - luma[match[:, 1:]])
    check(gaps.max() <= 0.04, "unmatched luminance")
    return original, pool, match, gaps


def decisions(x, y_start, original, pool, seed):
    fit = regress(x[original], y_start, 11)
    q = x[pool]
    top, seq = acquisition(fit, q)
    return dict(
        uniform=np.random.default_rng(seed + 101).permutation(pool)[:50],
        low_iou=pool[np.argsort(infer(fit, q), kind="stable")[:50]],
        dark=pool[np.argsort(q[:, 0], kind="stable")[:50]],
        top_variance=pool[top],
        greedy_variance=pool[seq],
    )


def evaluate(x, y, pick, ev, ids, wet):
    fit = regress(x[pick], y[pick], 11)
    estimated = infer(fit, x[ev]).clip(0, 1)
    chosen = np.zeros(len(ev), bool)
    chosen[np.lexsort((ids[ev], estimated))[: len(ev) // 5]] = True
    err = np.abs(y[ev] - estimated)
    low = y[ev] < THRESHOLD
    out = {}
    for key, g in [("all", np.ones(len(ev), bool)), ("wet", wet[ev])]:
        hits = (low & g & chosen).sum()
        out[key + "_mae"] = np.nanmean(err[g])
        out[key + "_recall"] = hits / (low & g).sum()
        out[key + "_precision"] = hits / (chosen & g).sum()
    return out


def summarize():
    if (RAIN / "summary.done").exists():
        verify(RAIN / "summary.done")
        return
    full, paired = defaultdict(list), defaultdict(list)
    evidence = []
    for i in range(REPEAT * FOLDS):
        p = RAIN / "rotations" / f"{i:03d}.csv"
        verify(p.with_suffix(".done"))
        evidence.append(p.with_suffix(".done"))
        arms = defaultdict(dict)
        for row in readrows(p):
            arms[row["detector"], row["seed"]][row["method"]] = row
        check(len(arms) == 6, "incomplete cells")
        for (m, _), methods in arms.items():
            check(
                len(methods) == 6 and int(methods["tagged"]["n_wet"]) == 25,
                "bad controls",
            )
            for name, r in methods.items():
                for col in (
                    "n_wet",
                    "n_snow",
                    "n_rain",
                    "match_luma_gap",
                    "wet_mae",
                    "all_mae",
                    "wet_recall",
                    "all_recall",
                    "wet_precision",
                    "all_precision",
                ):
                    full[m, name, col].append(float(r[col]))
                    paired[m, name, col].append(
                        float(r[col]) - float(methods["uniform"][col])
                    )
    for path, bucket in [("summary", full), ("versus_uniform", paired)]:
        rows(RAIN / (path + ".csv"), stats(bucket, ("detector", "method", "metric")))
    seal(
        RAIN / "summary.done",
        [
            RAIN / "plan.done",
            RAIN / "summary.csv",
            RAIN / "versus_uniform.csv",
            *evidence,
        ],
        unix=time.time(),
    )


def main():
    setup()
    z, data = rotation_data()
    meta = readrows(D / "val_meta.csv")
    ids = z["ids"]
    np.testing.assert_array_equal(ids, [r["id"] for r in meta])
    wx, scene, hr = [
        np.array([r[k] for r in meta]) for k in ("weather", "scene", "timeofday")
    ]
    wet = np.isin(wx, ["rainy", "snowy"])
    luma = data["public"][0][:, 0]
    np.testing.assert_array_equal(luma, data["b0"][0][:, 0])
    start = time.time()
    for i in range(REPEAT * FOLDS):
        dst = RAIN / "rotations" / f"{i:03d}.csv"
        marker = dst.with_suffix(".done")
        if marker.exists():
            check(verify(marker)["code"] == sha(Path(__file__)), "source drift")
            continue
        tr, ev = slices(z, *divmod(i, FOLDS))
        records = []
        for seed in SEEDS:
            a, pool, match, gaps = design(tr, seed, luma, wx, scene, hr)
            check(np.isin(np.r_[a, pool], tr).all(), "test input in training")
            for m in DETECTORS:
                x, y = data[m]
                arms = decisions(x, y[a], a, pool, seed)
                arms["tagged"] = np.r_[match[:, 0], match[:, 1]]
                for name, new in arms.items():
                    check(
                        len(np.unique(new)) == len(new) == 50
                        and np.isin(new, pool).all(),
                        "bad selection",
                    )
                    result = evaluate(x, y, np.r_[a, new], ev, ids, wet)
                    records.append(
                        dict(
                            detector=m,
                            seed=seed,
                            method=name,
                            n_wet=wet[new].sum(),
                            n_snow=(wx[new] == "snowy").sum(),
                            n_rain=(wx[new] == "rainy").sum(),
                            match_luma_gap=gaps.mean(),
                            worst_gap=gaps.max(),
                            group_digest=digest(match.astype("<i4").tobytes()),
                            ids=" ".join(ids[new]),
                            **result,
                        )
                    )
        rows(dst, records)
        seal(marker, [dst], unix=time.time(), code=sha(Path(__file__)))
        print(
            i + 1, round(time.time() - start, 1), time.strftime("%H:%M:%S"), flush=True
        )
    summarize()


if __name__ == "__main__":
    main()
