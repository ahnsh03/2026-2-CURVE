"""Fixed MORAI detector: refit only one output or calibrate the original mean."""

import sys

import numpy as np
from bddio import (
    BUDGETS,
    ROOT,
    SEEDS,
    SIZES,
    A,
    C,
    D,
    G,
    S,
    check,
    read,
    readrows,
    rows,
    save,
    seal,
    sha,
    verify,
    write,
)
from metrics import load, score
from protocol import MORAI_SHA
from rank import order, output

from quality_estimation.gp22_features import COLUMNS
from quality_estimation.joint_review import JointReview
from quality_estimation.spatial_gp import SpatialQualityGP

BASE = G / "morai_refit"


def affine(x, y):
    d = x - x.mean()
    a = max(0.0, float(d @ (y - y.mean()) / (d @ d))) if np.ptp(x) else 0.0
    return a, float(y.mean() - a * x.mean())


def review():
    c = read(ROOT / "models/online/current.json")
    bundle = ROOT / "models/review/gp-cumulative-joint22-20261220/primary"
    check(
        c["perception_identity"]["checkpoint_sha256"] == MORAI_SHA
        and sha(bundle / "bundle_manifest.json")
        == "7a838d999815f5d502afbf8bd7e432d50a8646c8e2e7e9222a5ea287862dfd9b",
        "runtime identity",
    )
    return JointReview(bundle, c["perception_identity"])


def refit():
    if (C / "refit_sealed.done").exists():
        verify(C / "refit_sealed.done")
        return
    verify(C / "transfer_sealed.done")
    for part in ("transfer", "transfer_gp", "transfer_qa"):
        check(
            read(C / (part + ".done"))["model_sha"] == MORAI_SHA,
            "unexpected perception ID",
        )
    BASE.mkdir(exist_ok=True)
    train = load("transfer_gp", ("x", "env", "masks"))
    val = load("transfer", ("x", "env"))
    ids = val["ids"]
    check(not set(ids) & set(train["ids"]), "split leakage")
    with np.load(D / "gp_labels.npz") as lab:
        check(
            np.array_equal([r["id"] for r in readrows(D / "gp.csv")], train["ids"])
            and len(lab["lane"]) == len(train["ids"]),
            "labels not aligned",
        )
        target = score(train["masks"], lab["lane"])["iou"]
    del train["masks"]
    runtime = review()
    prior = runtime.predict(train["x"], train["env"])["estimated_iou"]
    check(run_prior(val, runtime), "failed reproduction")
    with np.load(S / "transfer_scores.npz") as z:
        base = z["gp"]
    save(BASE / "train.npz", ids=train["ids"], prior=prior, target=target)
    ranks, scores = {}, {}
    for seed in SEEDS:
        seq = np.random.default_rng(seed).permutation(len(target))
        for n in SIZES:
            key = f"gp{n}_s{seed}"
            sub = seq[:n]
            ix = sub[np.isfinite(target[sub])]
            a, b = affine(prior[ix], target[ix])
            path = BASE / (key + ".npz")
            gp = SpatialQualityGP().fit(train["x"][ix], target[ix, None])
            gp.feature_names_ = np.array(COLUMNS)
            gp.checkpoint_sha256_ = np.asarray(MORAI_SHA)
            gp.target_names_ = np.array(["iou"])
            gp.regions_sha256_ = np.array(runtime.profile.regions_sha256)
            gp.profile_version_ = np.array(runtime.profile.version)
            gp.save(path)
            mu = gp.predict_mean(val["x"]).clip(0, 1).ravel()
            gp2 = SpatialQualityGP.load(path)
            np.testing.assert_allclose(
                gp2.predict_mean(val["x"]).clip(0, 1).ravel(), mu, atol=1e-10
            )
            ranks[key] = order(ids, mu)
            scores[key] = mu
            scores["affine_" + key] = (a * base + b).clip(0, 1)
            draw = train["ids"][sub].tolist()
            check(draw == read(G / (key + ".json"))["sampled_ids"], "different draw")
            write(
                path.with_suffix(".json"),
                dict(
                    n=n,
                    seed=seed,
                    n_used=len(ix),
                    slope=a,
                    intercept=b,
                    sampled_ids=draw,
                    training_ids=train["ids"][ix].tolist(),
                    model_sha=MORAI_SHA,
                ),
            )
            print(key, len(ix), flush=True)
    output(
        "refit",
        ids,
        ranks,
        scores,
        sorted(BASE.glob("*"))
        + [C / "transfer_sealed.done", C / "transfer_gp.done", C / "transfer_qa.done"],
    )


def run_prior(val, rt):
    # Independent check of the ranking, including OOD precedence and ID ties.
    out = rt.predict(val["x"], val["env"])
    ids = val["ids"]
    with np.load(S / "transfer_scores.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        np.testing.assert_allclose(out["estimated_iou"], z["gp"], atol=1e-10)
        threshold = np.where(z["ood"], 0.60, np.where(z["cluster"] < 2, 0.50, 0.70))
        np.testing.assert_allclose(threshold, z["threshold"])
        margin = z["gp"] - threshold
        k = np.lexsort((ids, np.where(margin < 0, -z["utility"], margin), margin >= 0))
        np.testing.assert_array_equal(k, z["order_Gate"])
    return True


def evaluate():
    from evaluate import compute, get_scores, stat

    verify(C / "transfer_evaluated.done")
    z, orders = get_scores("refit")
    with np.load(A / "transfer_truth.npz") as q:
        y = {k: q[k] for k in q.files}
    np.testing.assert_array_equal(z["ids"], y["ids"])
    rec = []
    for n in SIZES:
        for seed in SEEDS:
            key = f"gp{n}_s{seed}"
            info = read(BASE / (key + ".json"))
            ix = orders[key]
            np.testing.assert_array_equal(ix, order(z["ids"], z[key]))
            check(
                [r["id"] for r in readrows(S / ("refit_" + key + ".csv"))]
                == z["ids"][ix].tolist(),
                "wrong selection IDs",
            )
            for pct in BUDGETS:
                log = dict(
                    labels=n,
                    seed=seed,
                    n_used=info["n_used"],
                    slope=info["slope"],
                    intercept=info["intercept"],
                    budget=pct,
                    **stat(y["iou"], z[key]),
                    affine_mae=stat(y["iou"], z["affine_" + key])["mae"],
                    **compute(y, ix[: len(ix) * pct // 100]),
                )
                rec.append(log)
    summary = []
    for n in SIZES:
        sub = [r for r in rec if r["budget"] == 20 and r["labels"] == n]
        row = dict(labels=n)
        for field in (
            "n_used",
            "mae",
            "affine_mae",
            "rmse",
            "spearman",
            "hits",
            "precision",
            "low_hits",
            "low_recall",
            "selected_mean_iou",
        ):
            values = [r[field] for r in sub]
            row[field] = np.mean(values)
            row[field + "_std"] = np.std(values, ddof=1)
        summary.append(row)
    rows(A / "refit_metrics.csv", rec)
    rows(A / "refit_aggregate.csv", summary)
    seal(
        C / "refit_evaluated.done",
        [
            C / "refit_sealed.done",
            C / "transfer_evaluated.done",
            A / "refit_metrics.csv",
            A / "refit_aggregate.csv",
        ],
    )
    print("Refit audit passed, 18 GP models, 18 affine calibrations, three budgets.")


if __name__ == "__main__":
    if sys.argv[1:] == ["rank"]:
        refit()
    elif sys.argv[1:] == ["evaluate"]:
        evaluate()
    else:
        raise SystemExit("Choose rank or evaluate")
