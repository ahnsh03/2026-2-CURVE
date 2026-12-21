"""Only GP-training labels can be used here. Rankings are saved before evaluation."""

import time

import numpy as np
from bddio import (
    C,
    D,
    G,
    R,
    S,
    check,
    digest,
    read,
    readrows,
    rows,
    save,
    seal,
    sha,
    verify,
    write,
)
from geometry_context import BRANCHES, GRID, HELD, PHASE, SHA, H, build
from rank import order

from quality_estimation.spatial_gp import SpatialQualityGP


def data(split):
    meta = verify(C / f"{PHASE}_{split}.done")
    check(
        meta["design"] == sha(C / f"{PHASE}_plan.done") and meta["model"] == SHA,
        "different study",
    )
    parts = []
    for name in meta["sha256"]:
        with np.load(R / name) as z:
            parts.append({k: z[k] for k in z.files if k != "model_sha"})
    table = {k: np.concatenate([v[k] for v in parts]) for k in parts[0]}
    check(
        table["ids"].tolist() == [v["id"] for v in readrows(D / f"{split}.csv")],
        "input order",
    )
    return table


def fit():
    verify(C / f"{PHASE}_plan.done")
    verify(C / "bdd_sealed.done")
    if (C / f"{PHASE}_rank.done").exists():
        verify(C / f"{PHASE}_rank.done")
        return
    check(not (H / f"{HELD}_truth.npz").exists(), "new labels already opened")
    training = data("gp")
    evals = {split: data(split) for split in [HELD, "val"]}
    with np.load(G / "gp_labels.npz") as z:
        np.testing.assert_array_equal(z["ids"], training["ids"])
        y = np.column_stack([z[k] for k in ("iou", "near", "far", "off_fp")])
    preds = {k: {"ids": q["ids"]} for k, q in evals.items()}
    items = []
    records = []
    out = H / "models"
    out.mkdir(exist_ok=True)
    for branch in BRANCHES:
        for mode, seed in [("iou", 42), ("iou", 43), ("iou", 44), ("spatial", 42)]:
            name = f"{branch}_{mode}_{seed}"
            root = f"gp1400_s{seed}" if mode == "iou" else "spatial1400_s42"
            ids = read(G / (root + ".json"))["training_ids"]
            ix = np.random.default_rng(seed).permutation(len(y))[:1400]
            ix = ix[np.isfinite(y[ix, 0])]
            check(training["ids"][ix].tolist() == ids, "original GP draw")
            names, fit_x, test_x = build(branch, training, evals, ix, items, name)
            if branch == BRANCHES[0]:
                path = (
                    R / "09_geometry/models" / (name + ".npz")
                    if GRID
                    else G / (root + ".npz")
                )
            else:
                path = out / (name + ".npz")
                gp = SpatialQualityGP().fit(
                    fit_x, y[ix, :1] if mode == "iou" else y[ix]
                )
                gp.feature_names_ = np.array(names)
                gp.checkpoint_sha256_ = np.array(SHA)
                gp.target_names_ = np.array(
                    ["iou"] if mode == "iou" else ["iou", "near", "far", "off_fp"]
                )
                gp.regions_sha256_ = np.asarray(
                    digest((branch + sha(H / "design.json")).encode())
                )
                gp.profile_version_ = np.asarray("bdd-geometry-" + branch)
                gp.save(path)
            gp = SpatialQualityGP.load(path)
            check(
                gp.feature_names_.tolist() == names
                and str(gp.checkpoint_sha256_) == SHA,
                "GP identity",
            )
            items.append(path)
            records.append(dict(name=name, inputs=names, weights=sha(path), ids=ids))
            for split, data_ in evals.items():
                xx = test_x[split]
                mu = gp.predict_mean(xx)
                score = (
                    mu[:, 0].clip(0, 1)
                    if mode == "iou"
                    else -(mu[:, 1:] @ [1, 0.25, 0.5])
                )
                idx = order(data_["ids"], score)
                if GRID and branch == "global11" and split == "val":
                    with np.load(R / "09_geometry/val_scores.npz") as base:
                        np.testing.assert_array_equal(
                            base["rank_" + name], np.argsort(idx) + 1
                        )
                if branch == "fixed20" and split == "val":
                    with np.load(S / "bdd_scores.npz") as old:
                        orig = root if mode == "iou" else "Spatial"
                        np.testing.assert_array_equal(old["order_" + orig], idx)
                preds[split][name] = score
                preds[split]["rank_" + name] = np.argsort(idx) + 1
            print(name, "ok", flush=True)
    if GRID:
        for split in preds:
            v = evals[split]
            preds[split]["rank_Entropy"] = (
                np.argsort(order(v["ids"], -v["entropy"])) + 1
            )
    write(H / "models.json", records)
    for split, p in preds.items():
        path = H / (split + "_scores.npz")
        save(path, **p)
        items.append(path)
        csvp = H / (split + "_ranks.csv")
        rows(
            csvp,
            (
                dict(
                    id=str(v),
                    **{k[5:]: a[i] for k, a in p.items() if k.startswith("rank_")},
                )
                for i, v in enumerate(p["ids"])
            ),
        )
        items.append(csvp)
    seal(
        C / f"{PHASE}_rank.done",
        items
        + [
            H / "models.json",
            C / f"{PHASE}_plan.done",
            *[C / f"{PHASE}_{split}.done" for split in [HELD, "val", "gp"]],
        ],
        sealed_unix=time.time(),
    )


if __name__ == "__main__":
    fit()
