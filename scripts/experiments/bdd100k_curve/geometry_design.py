"""Focused geometry comparison with a new holdout, locked before its GT is read."""

import os
import zipfile
from pathlib import Path

import numpy as np
from bddio import (
    C,
    D,
    R,
    check,
    digest,
    read,
    readrows,
    rows,
    seal,
    sha,
    temp,
    verify,
    write,
)

H = R / "09_geometry"
BRANCHES = ["fixed20", "nohood20", "global11"]
SUBSET = [0, 1, 2, 3, 5, 7, 8, 9, 10, 11, 18]
DESIGN = dict(
    seed=20261222,
    n=5000,
    holdout="train remainder, unique SHA and ID, exclude all val, QA, model train, GP pool and dev; no labels or tags read for selection",
    diagnostic="original val previously examined; use as secondary replication only",
    detector="BDD-B0-s15000",
    sha=read(C / "trained.done")["model_sha"],
    frozen=sha(C / "experiment.json"),
    variants=BRANCHES,
    fixed20="unchanged GP20 including drive disagreement N,F",
    nohood20="reassign hood pixels to near left or right at frame center, same features; do not move horizon",
    global11="whole image, no fixed camera regions; same 10 appearance and lane statistics plus global drive disagreement",
    global_indices=SUBSET,
    fit="identical BDD GP draws, 1400, 42/43/44 for IoU, seed42 spatial companion; fixed kernel and weights; no tuning",
    primary="mean absolute error of full-frame IoU, paired 95% bootstrap of difference to fixed20, 2000 resamples by ID on the mean absolute error over three fits",
    other="Spearman, full IoU below 0.25 hits, 20 percent review. Spatial GP and previous error proxy secondary only. Fixed labels, no GT at selection.",
    label_policy="unchanged original binary threshold >1, INTER_NEAREST 640x360. Undefined IoU if both empty. No modifications.",
)


def generate(*, grid=False):
    h, definition, split_name, stage = (
        (R / "10_grid", GRID, "gridtest", "grid_plan")
        if grid
        else (H, DESIGN, "holdout", "geometry_plan")
    )
    h.mkdir(exist_ok=True)
    if (C / (stage + ".done")).exists():
        verify(C / (stage + ".done"))
        check(read(h / "design.json") == definition, "changed design")
        return
    ids = set()
    hashes = set()
    for split in ["train", "dev", "qa", "gp", "val"] + (["holdout"] if grid else []):
        table = readrows(D / (split + ".csv"))
        ids.update(v["id"] for v in table)
        hashes.update(v["sha256"] for v in table)
    unused = []
    for rec in sorted(readrows(D / "train_all.csv"), key=lambda r: r["id"]):
        if rec["id"] in ids or rec["sha256"] in hashes:
            continue
        unused.append(rec)
        hashes.add(rec["sha256"])
    group = [
        unused[j]
        for j in np.random.default_rng(definition["seed"]).permutation(len(unused))[
            : definition["n"]
        ]
    ]
    check(len(group) == definition["n"], "insufficient holdout")
    path = D / (split_name + ".jpgs")
    src = Path(os.environ["DATA"]) / "archives/bdd100k_images_100k.zip"
    with zipfile.ZipFile(src) as z, open(temp(path), "wb") as f:
        idx = {
            Path(r.filename).stem: r
            for r in z.infolist()
            if r.filename.endswith(".jpg") and Path(r.filename).parent.name == "train"
        }
        for row in sorted(group, key=lambda v: idx[v["id"]].header_offset):
            data = z.read(idx[row["id"]])
            check(digest(data) == row["sha256"], "image drift")
            row["offset"] = f.tell()
            f.write(data)
    temp(path).replace(path)
    rows(D / (split_name + ".csv"), group)
    write(h / "design.json", definition)
    seal(
        C / (stage + ".done"),
        [
            path,
            D / (split_name + ".csv"),
            h / "design.json",
            C / "experiment.json",
            C / "trained.done",
        ],
        eligible=len(unused),
    )
    print(
        "Fresh holdout drawn from",
        len(unused),
        "unused IDs. Conditions and data frozen.",
    )


GRID = dict(
    seed=20261223,
    n=5000,
    detector=DESIGN["sha"],
    base=DESIGN["frozen"],
    data="new unique train IDs and hashes excluding all prior training, evaluation and reference images. val is secondary only, already inspected.",
    comparison=["global11", "grid55", "pca23"],
    grid="640x360 after removing padding. Four rows of two 320x90 cells. Luma, log lane mass, soft IoU proxy, near-paint contrast at predicted pixels, lane disagreement with drivable output. Four differences in soft score and normalized mass across row pairs 2 to 3 and 3 to 4. Keep the 11 whole-image columns.",
    pca="Train-only column standardization of 44 local columns and SVD. Keep 12 PCs, concatenate with uncompressed global11. No optimization.",
    fit=DESIGN["fit"],
    primary="Full-frame IoU MAE on defined IDs. Paired 2,000-fold bootstrap vs global11. Use same GP draws across arms.",
    other=DESIGN["other"],
    label_policy=DESIGN["label_policy"],
    budget=0.20,
)
if __name__ == "__main__":
    import sys

    generate(grid="--grid" in sys.argv)
