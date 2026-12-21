"""Seal GT-free rankings. Uses only training labels. No access to DATA or validation masks."""

import time

import numpy as np
from bddio import (
    BUDGETS,
    ROI,
    ROOT,
    SEED,
    SEEDS,
    SIZES,
    C,
    D,
    G,
    M,
    S,
    check,
    read,
    rows,
    save,
    seal,
    sha,
    verify,
    write,
)
from metrics import counts, load, score
from protocol import FEATURES, MORAI_SHA

from quality_estimation.joint_review import JointReview
from quality_estimation.spatial_gp import SpatialQualityGP


def order(ids, scores):
    check(len(set(ids)) == len(ids) and np.isfinite(scores).all(), "invalid scores/ids")
    return np.lexsort((ids, scores))


def per_model(z, x, ix, target, tag):
    fp = G / (tag + ".npz")
    ok = np.isfinite(target[ix, 0])
    main = read(C / "trained.done")["model_sha"]
    if fp.exists():
        gp = SpatialQualityGP.load(fp)
        check(
            gp.feature_names_.tolist() == FEATURES
            and str(gp.checkpoint_sha256_) == main,
            "GP identity",
        )
        check(
            read(fp.with_suffix(".json"))["training_ids"] == z["ids"][ix[ok]].tolist(),
            "GP records",
        )
    else:
        gp = SpatialQualityGP().fit(z["x"][ix[ok]], target[ix[ok]])
        gp.feature_names_ = np.array(FEATURES)
        gp.checkpoint_sha256_ = np.asarray(main)
        gp.target_names_ = np.array(["iou", "near", "far", "off_fp"][: target.shape[1]])
        gp.profile_version_ = np.array("roi9-front-v1")
        gp.regions_sha256_ = np.array(sha(ROI))
        write(
            fp.with_suffix(".json"),
            dict(
                sampled_ids=z["ids"][ix].tolist(),
                training_ids=z["ids"][ix[ok]].tolist(),
                n_used=int(ok.sum()),
                n_requested=len(ix),
                model_sha=main,
                features=FEATURES,
            ),
        )
        tmp = fp.with_suffix(".building.npz")
        if tmp.exists():
            tmp.unlink()
        gp.save(tmp)
        tmp.replace(fp)
        gp = SpatialQualityGP.load(fp)
    mean, cov = gp.predict(x, observation=False)
    sd = np.sqrt(np.maximum(cov[:, 0, 0], 0))
    check(np.isfinite(sd).all() and np.isfinite(mean).all(), "nonfinite GP")
    return mean, sd


def output(label, ids, ranks, preds, extras):
    files = []
    for n, o in ranks.items():
        check(np.array_equal(np.sort(o), np.arange(len(ids))), "permutation")
        path = S / (label + "_" + n + ".csv")
        rows(
            path,
            (
                dict(
                    rank=k + 1,
                    id=ids[j],
                    **{f"selected_{b}": int(k < len(ids) * b // 100) for b in BUDGETS},
                )
                for k, j in enumerate(o)
            ),
        )
        files.append(path)
    path = S / (label + "_scores.npz")
    save(path, ids=ids, **preds, **{"order_" + k: v for k, v in ranks.items()})
    files.append(path)
    seal(
        C / (label + "_sealed.done"),
        files + extras + [C / "experiment.json"],
        n=len(ids),
        sealed_unix=time.time(),
    )


def run():
    if (C / "bdd_sealed.done").exists():
        verify(C / "bdd_sealed.done")
        return
    check(not (D / "val_labels.npz").exists(), "GT already revealed")
    for split in ("dev", "gp"):
        z = load(split, ("masks", "x") if split == "gp" else ("masks", "drive"))
        with np.load(D / (split + "_labels.npz")) as t:
            target = score(z["masks"], t["lane"])
            if split == "dev":
                d = counts(score(z["drive"], t["drive"]))
                write(M / "dev.json", dict(lane=counts(target), drive=d))
        print(split, counts(target), flush=True)
        save(G / (split + "_labels.npz"), ids=z["ids"], **target)
    del z["masks"]
    val = load("val", ("entropy", "x"))
    ids = val["ids"]
    check(not set(ids) & set(z["ids"]), "GP overlap")
    scores = {"entropy": val["entropy"]}
    ranks = {
        "Entropy": order(ids, -val["entropy"]),
        "Random": np.random.default_rng(SEED).permutation(len(ids)),
    }
    yy = np.column_stack([target[k] for k in ("iou", "near", "far", "off_fp")])
    for seed in SEEDS:
        seq = np.random.default_rng(seed).permutation(len(z["ids"]))
        for n in SIZES[::-1]:
            name = f"gp{n}_s{seed}"
            mean, sd = per_model(z, val["x"], seq[:n], yy[:, :1], name)
            mu = mean[:, 0].clip(0, 1)
            scores[name] = mu
            scores["sd_" + name] = sd
            ranks[name] = order(ids, mu)
            print("fit", name, "used", np.isfinite(yy[seq[:n], 0]).sum(), flush=True)
    seq = np.random.default_rng(42).permutation(len(z["ids"]))[:1400]
    mean, _ = per_model(z, val["x"], seq, yy, "spatial1400_s42")
    scores["utility"] = mean[:, 1:] @ np.array([1.0, 0.25, 0.5])
    ranks["Spatial"] = order(ids, -scores["utility"])
    output(
        "bdd",
        ids,
        ranks,
        scores,
        sorted(G.glob("*"))
        + [C / f for f in ["trained.done", "gp.done", "val.done", "prepare.done"]],
    )
    print("SEALED BDD", flush=True)


def transfer():
    if (C / "transfer_sealed.done").exists():
        verify(C / "transfer_sealed.done")
        return
    conf = read(ROOT / "models/online/current.json")
    check(
        conf["perception_identity"]["checkpoint_sha256"]
        == MORAI_SHA
        == read(C / "transfer.done")["model_sha"],
        "frozen GP22",
    )
    bundle = ROOT / conf["review_root"] / "primary"
    check(
        sha(bundle / "bundle_manifest.json") == conf["bundle_manifest_sha256"],
        "GP22 manifest",
    )
    review = JointReview(bundle, conf["perception_identity"])
    z = load("transfer", ("x", "env", "entropy"))
    ids = z["ids"]
    pred = review.predict(z["x"], z["env"])
    sel, _, _ = review.select_with_features(ids, pred, len(ids), z["x"])
    mu = pred["estimated_iou"]
    orders = dict(
        Random=np.random.default_rng(SEED).permutation(len(ids)),
        Entropy=order(ids, -z["entropy"]),
        GP22=order(ids, mu),
        Gate=sel,
    )
    out = dict(
        gp=mu,
        sd=pred["quality_latent_sd"],
        cluster=pred["environment_cluster"],
        ood=pred["environment_ood"],
        threshold=pred["review_threshold"],
        utility=pred["priority_percentile"],
    )
    output("transfer", ids, orders, out, [C / "transfer.done"])
    print("SEALED TRANSFER", flush=True)


if __name__ == "__main__":
    import sys

    if "--transfer" in sys.argv:
        transfer()
    else:
        run()
