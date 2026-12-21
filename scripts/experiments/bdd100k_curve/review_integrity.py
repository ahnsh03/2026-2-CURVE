"""Independently join the published lists to masks and check repeated calibration splits."""

import time
from collections import Counter
import numpy as np
from bddio import D, R, check, read, readrows, rows, seal, sha, verify, write
from context_plan import J
from medium_plan import HASHES, WEIGHTS
from review_acquisition import K
from review_alarm import Z
from review_blocks import FOLDS, REPEAT, V
from review_guard import W
from review_inputs import load
from review_plan import CASES, Q, SEEDS
from review_shift import X
from review_transfer import Y
from review_spatial import L, subset
from review_weather import RAIN

A = R / "24_report"


def controls():
    check(
        read(Q / "truth.done")["fresh_gt_started"] > read(Q / "rank.done")["unix"],
        "unlocked before ranking",
    )
    for key, model in WEIGHTS.items():
        check(sha(model) == HASHES[key], "detector changed")
    evidence = [
        Q / "verify.done",
        V / "summary.done",
        W / "eval.done",
        J / "eval.done",
        J / "verified.done",
        X / "summary.done",
        Y / "summary.done",
        Z / "summary.done",
        K / "summary.done",
        L / "summary.done",
        L / "repeat" / "summary.done",
        RAIN / "summary.done",
    ]
    for f in evidence:
        verify(f)
    check(read(Y / "summary.done")["replayed"] == 3600, "refit counts")
    check(read(J / "verified.done")["n"] == 37960, "encoder mask count")
    check(
        read(L / "repeat" / "summary.done")["recovered_original_rankings"] == 2400,
        "ranking digest count",
    )
    return evidence


def check_fixed():
    totals = Counter()
    for case in CASES:
        ids, obs = subset(case, False)
        t = load(Q / f"{case}_truth.npz")
        np.testing.assert_array_equal(ids, t["ids"])
        g = t["t"][:, 0] + t["t"][:, 2]
        p = t["t"][:, 0] + t["t"][:, 1]
        union = t["t"].sum(1)
        low = t["t"][:, 0] * 4 < union
        miss = (g > 0) & (p == 0)
        np.testing.assert_array_equal(low, obs["low"])
        expected = np.arange(1, len(ids) + 1)
        for seed in SEEDS:
            for base, file, suffix in [
                (W, "by_seed.csv", ""),
                (J, "by_seed.csv", "_scores"),
                (Z, "fixed.csv", ""),
            ]:
                z = load(base / f"{case}_{seed}{suffix}.npz")
                np.testing.assert_array_equal(ids, z["ids"])
                if base == Z:
                    a, b = set(z["fit_ids"]), set(z["cut_ids"])
                    check(
                        len(a) == 1000
                        and len(b) == 400
                        and not a & b
                        and not (a | b) & set(ids),
                        "alarm overlap",
                    )
                for r in readrows(base / file):
                    if (r["case"], int(r["seed"])) != (case, seed):
                        continue
                    if base == Z:
                        mask = z[r["method"]]
                        check(
                            mask.dtype == np.bool_ and int(r["selected"]) == mask.sum(),
                            "alarm count",
                        )
                        np.testing.assert_allclose(
                            (mask & miss).sum() / miss.sum(), float(r["full_recall"])
                        )
                    else:
                        ranks = z[("rank_" if base == J else "") + r["method"]]
                        np.testing.assert_array_equal(np.sort(ranks), expected)
                        mask = ranks <= len(ids) // 5
                        check(int(r["budget"]) == mask.sum(), "review count")
                        check(int(r["miss_hit"]) == (mask & miss).sum(), "full misses")
                    check(
                        int(r["hits"]) == (mask & low).sum()
                        and int(r["blank"]) == (mask & (union == 0)).sum(),
                        "adjudication mismatch",
                    )
                    np.testing.assert_allclose(
                        [float(r["precision"]), float(r["recall"])],
                        [
                            (mask & low).sum() / mask.sum(),
                            (mask & low).sum() / low.sum(),
                        ],
                        rtol=0,
                        atol=1e-12,
                    )
                    totals[base.name] += 1
        spatial = load(L / f"{case}_rank.npz")
        np.testing.assert_array_equal(ids, spatial["ids"])
        img_event = (obs["near_gt"] >= 200) & (
            obs["near_gt_hit"] * 5 < obs["near_gt"] * 4
        )
        img_event |= (obs["near_pred"] >= 50) & (
            obs["near_pred_hit"] * 5 < obs["near_pred"] * 4
        )
        img_event |= (obs["off_pred"] >= 100) & (
            obs["off_pred_hit"] * 5 < obs["off_pred"] * 4
        )
        np.testing.assert_array_equal(img_event, obs["event"])
        for r in readrows(L / "all_seeds.csv"):
            if r["case"] != case:
                continue
            budget = len(ids) * int(r["budget_pct"]) // 100
            keep = spatial[r["method"] + "_" + r["seed"]] <= budget
            truth = obs[r["target"]]
            check(keep.sum() == budget and int(r["k"]) == budget, "spatial budget")
            check(
                (keep & truth).sum() == int(r["hits"])
                and truth.sum() == int(r["total"]),
                "spatial counts",
            )
            totals[L.name] += 1
    check(
        totals == {W.name: 180, J.name: 162, Z.name: 81, L.name: 1485},
        "missing fixed comparisons",
    )
    return dict(totals)


def check_rotations():
    z = load(V / "layouts.npz")
    tags = {t["id"]: t for t in readrows(D / "val_meta.csv")}
    np.testing.assert_array_equal(z["ids"], list(tags))
    info = []
    for i in range(FOLDS * REPEAT):
        rep, fold = divmod(i, FOLDS)
        train = z["fold"][rep] == fold
        check(train.sum() == 2000 and (~train).sum() == 8000, "partition size")
        for key in ("ids", "prefix", "hashes"):
            check(set(z[key][train]).isdisjoint(z[key][~train]), "test overlap")
        known = set(z["ids"][train])
        for folder in (V, W, J, X, Y, Z, K, L / "repeat", RAIN):
            parent = folder / "rotations" if folder != L / "repeat" else folder
            verify(parent / f"{i:03d}.done")
        picked = load(V / "rotations" / f"{i:03d}.npz")
        check(len(picked) == 12, "draw count")
        for _, ix in picked.items():
            check(
                len(ix) == 1400
                and all(train[ix])
                and len(set(z["hashes"][ix])) == 1400,
                "repeated or leaked training sample",
            )
        for seed in SEEDS:
            a, b = (picked[m + str(seed) + "_rnd"] for m in ("b0", "public"))
            np.testing.assert_array_equal(a, b)
            for m in ("b0", "public"):
                np.testing.assert_array_equal(
                    a[:50], picked[m + str(seed) + "_act"][:50]
                )
        n = 0
        for folder, key, metric in [(K, "selected", "n_night"), (RAIN, "ids", "n_wet")]:
            for r in readrows(folder / "rotations" / f"{i:03d}.csv"):
                chosen = r[key].split()
                check(
                    len(chosen) == len(set(chosen)) == 50 and known.issuperset(chosen),
                    "acquisition leakage",
                )
                expected = sum(
                    tags[k]["timeofday"] == "night"
                    if folder == K
                    else tags[k]["weather"] in {"rainy", "snowy"}
                    for k in chosen
                )
                check(int(r[metric]) == expected, "wrong metadata count")
                if folder == RAIN:
                    check(float(r["worst_gap"]) <= 0.04, "incorrect matching")
                n += 1
        check(n == 90, "missing acquisition arm")
        info.append(
            dict(
                assignment=i + 1,
                calibration=train.sum(),
                evaluation=(~train).sum(),
                shared_ids=0,
                shared_sha=0,
                shared_prefix=0,
                draws=len(picked),
                label_selections=n,
            )
        )
    return info


def main():
    A.mkdir(exist_ok=True)
    paths = controls()
    checks = check_fixed()
    rotations = check_rotations()
    result = dict(
        weights=HASHES,
        fixed=checks,
        rotation_count=len(rotations),
        matched_selections=sum(r["label_selections"] for r in rotations),
        calibration_arms=sum(r["draws"] for r in rotations),
        shared_ids=0,
        shared_prefix=0,
        shared_jpeg_sha=0,
        notes="Each repeated split reuses BDD100K val. ID prefixes are not verified cameras or sessions.",
    )
    if (A / "integrity.done").exists():
        verify(A / "integrity.done")
        check(read(A / "integrity.json") == result, "audit drift")
    else:
        write(A / "integrity.json", result)
        rows(A / "rotation_audit.csv", rotations)
        seal(
            A / "integrity.done",
            paths + [A / "integrity.json", A / "rotation_audit.csv"],
            unix=time.time(),
        )
    print(result)


if __name__ == "__main__":
    main()
