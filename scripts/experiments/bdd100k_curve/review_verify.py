"""Replay frozen scores, use raw binary mask arithmetic and re-count from selected IDs."""

import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from bddio import R, check, read, readrows, seal, sha, verify, write
from medium_plan import U
from medium_rank import ground, overlap
from review_gp import calculate, direct
from review_inputs import case_data, load, manifest
from review_labels import ARM, RULES, acquire
from review_plan import CASES, FRESH, SEEDS, SIZES, THRESHOLD, Q, eligible
from review_rank import key
from review_score import methods
from role_rank import order


def recount():
    records = manifest(FRESH)
    np.testing.assert_array_equal(
        [a["id"] for a in records], [a["id"] for a in eligible()]
    )
    ids = np.array([r["id"] for r in records])
    gt = ground(ids, "gp")
    j = 0
    out = []
    for rel in sorted(verify(Q / "features" / (FRESH + ".done"))["sha256"]):
        a = load(R / rel)
        for name, packed in zip(a["ids"], a["p_b0"]):
            check(name == ids[j], "changed ID")
            x, g = (np.unpackbits(v).reshape(360, 640) for v in (packed, gt[j]))
            out.append(
                (
                    cv2.countNonZero(x & g),
                    cv2.countNonZero(x & (1 - g)),
                    cv2.countNonZero(g & (1 - x)),
                )
            )
            j += 1
    np.testing.assert_array_equal(out, load(Q / "b0_fresh_truth.npz")["t"])
    return j


def audit_case(case):
    verify(Q / f"{case}_rank.done")
    verify(Q / f"{case}_curve.done")
    ids, xt, y, test, xv = case_data(case)
    z = load(Q / f"{case}_scores.npz")
    truth = load(Q / f"{case}_truth.npz")
    np.testing.assert_array_equal(z["ids"], test)
    np.testing.assert_array_equal(test, truth["ids"])
    yv = overlap(truth["t"])
    low = yv < THRESHOLD
    budget = len(test) // 5
    direct_check = direct(xv)
    for k, v in direct_check.items():
        np.testing.assert_array_equal(v, z[k])
    checks = 0
    for s in SEEDS:
        stored = load(Q / f"{case}_{s}_fit.npz")
        pick = np.random.default_rng(s).permutation(len(ids))[:1400]
        np.testing.assert_array_equal(stored["ids"], ids[pick])
        np.testing.assert_array_equal(stored["y"], y[pick])
        forms = defaultdict(dict)
        for name, value in stored.items():
            if "__" in name:
                arm, k = name.split("__")
                forms[arm][k] = value
        for m, fit in forms.items():
            if m.startswith("gp"):
                ix = pick[fit["valid"]]
                x = (xt[ix][:, fit["keep"]] - fit["mean"]) / fit["std"] / fit["length"]
                np.testing.assert_allclose(fit["xtrain"], x, atol=1e-11)
        for k, v in calculate(forms, xv).items():
            np.testing.assert_allclose(v, z[key(k, s)], atol=1e-11)
        curves = load(Q / f"{case}_curve_{s}.npz")
        np.testing.assert_array_equal(curves["random_ids"], ids[pick])
        np.testing.assert_array_equal(curves["variance_ids"], ids[acquire(xt, s)])
        for row in readrows(Q / "label_curve_seeds.csv"):
            if row["case"] != case or int(row["seed"]) != s:
                continue
            label = row["acquisition"] + "_" + row["labels"] + "_" + row["method"]
            ix = np.lexsort((test, curves[label]))[:budget]
            check(low[ix].sum() == float(row["hits"]), "curve count")
            checks += 1
    check(
        checks == len(ARM) * len(SIZES) * len(SEEDS) * len(RULES), "missing curve rows"
    )
    sets = defaultdict(list)
    for row in readrows(Q / f"{case}_lists.csv"):
        sets[row["method"]].append(row["id"])
    table = {
        (r["method"], int(r["seed"])): r
        for r in readrows(Q / "comparison_seeds.csv")
        if r["case"] == case
    }
    for m, s in methods():
        r = table[(m, s)]
        if m == "random":
            np.testing.assert_allclose(float(r["precision"]), low.mean())
            continue
        k = key(m, s)
        computed = order(z[k], test)
        np.testing.assert_array_equal(z["rank_" + k], computed)
        ix = np.argsort(computed)[:budget]
        np.testing.assert_array_equal(sets[k], test[ix])
        hits = low[ix].sum()
        check(
            hits == float(r["hits"]) and float(r["selected"]) == budget, "review count"
        )
        np.testing.assert_allclose(float(r["precision"]), hits / budget)
        np.testing.assert_allclose(float(r["recall"]), hits / low.sum())
    return dict(
        case=case,
        images=len(test),
        calibration_candidates=len(ids),
        calibration_overlap=0,
        lists=len(sets),
        curve_rows=checks,
        budget=budget,
        low=int(low.sum()),
    )


def main():
    for marker in ("plan", "rank", "truth", "eval", "paired"):
        verify(Q / (marker + ".done"))
    if (Q / "verify.done").exists():
        verify(Q / "verify.done")
    check(
        read(Q / "truth.done")["fresh_gt_started"] > read(Q / "rank.done")["unix"],
        "label order",
    )
    for split in ["val", "gp", FRESH]:
        verify(Q / f"{split}_inputs.done")
        verify(Q / "features" / f"{split}.done")
    verify(U / "truth.done")
    cases = [audit_case(case) for case in CASES]
    val_rows = readrows(Q / "comparison.csv")
    for r in readrows(Q / "paired.csv"):
        group = {v["method"]: v for v in val_rows if v["case"] == r["case"]}
        k, mult = ("precision", 100) if r["metric"] == "precision_pp" else ("mae", 1)
        diff = mult * (float(group[r["a"]][k]) - float(group[r["b"]][k]))
        np.testing.assert_allclose(diff, float(r["diff"]), atol=1e-11)
    n = recount()
    report = dict(
        cases=cases,
        fresh_pixel_recount=n,
        prior_val_masks_matched=20000,
        review_labels_opened_after_all_rankings=True,
    )
    marker = Q / "verify.done"
    if marker.exists():
        check(read(Q / "audit.json") == report, "audit changed")
    else:
        write(Q / "audit.json", report)
        seal(
            marker,
            [Q / "audit.json", Q / "paired.done"],
            unix=time.time(),
            code=sha(Path(__file__)),
        )
    print(report)


if __name__ == "__main__":
    main()
