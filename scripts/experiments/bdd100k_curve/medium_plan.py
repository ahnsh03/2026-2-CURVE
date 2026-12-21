"""Author-code scoring on the same ordered validation images for both detectors."""

import time
from collections import Counter

import numpy as np
from bddio import C, D, M, R, check, read, readrows, rows, seal, sha, verify, write

U = R / "13_medium"
MODELS = ("b0", "public")
SEEDS = (42, 43, 44)
SOURCE = U / "medium.pth"
WEIGHTS = dict(b0=M / "BDD-B0-s15000.pt", public=SOURCE)
HASHES = dict(
    b0="1184e10722151e8919aa78e8c30b7b252473ca738639754070dc5cd2b91634bc",
    public="04a7959946f687482256d1a499ee4e0ab5d523e9c1760be41e7e797dc65066ff",
)
SPEC = dict(
    question="Does low-IoU review transfer to author Medium? Freeze both detectors. No large model.",
    weights=HASHES,
    repo="90f1b8695ae311d5123b05f8534b2e11e42499d2",
    url="https://drive.google.com/drive/folders/1EqBzUw0b17aEumZmWYrGZmbx_XJqU-vz?usp=sharing",
    file="121z9XUh7_lgze8i6nS6Ne2HQ7ZG5_uG9",
    perception="val.csv order, 10000 fixed. 640x360 RGB bilinear +12 each side vertically 114. Float32 RGB /255, 16 images per batch, binary lane argmax. Remove 12 rows top and bottom. Author lane masks resized INTER_LINEAR then >1. Average 625 foreground batch IoUs, report pooled and per-defined-frame means separately. Author filesystem order unavailable.",
    primary="Global11 GP on same historical GP-train IDs using updated per-image IoUs (author masks), matched to each detector. Report on full val. Low = IoU<0.25. Undefined if both empty; no hit, stay in budget. Seed draw 1400 before filtering. Exact Matern 3/2, fixed length multiplier 2.8 and noise 0.05.",
    secondary="Author detector may have seen training images. As a sensitivity check draw 1400 per seed from a disjoint 2000 of val, test on remaining 8000. Repeat train-fit control on exactly these 8000. No test GT enters a ranking.",
    budget="20%, ties by image ID, ascending scores. Random expectation, soft-overlap confidence, isotonic confidence and matched GP. Also top-confidence quarter separately budgeted at 20%.",
    inference="Unadjusted paired bootstrap 2000 draws at fixed budget, conditional on trained models. Three fit seeds averaged. Frozen sample order. No model selection.",
    seeds=list(SEEDS),
    duplicates="Preserve full val. Keep both identical-JPEG pairs wholly in eval. Draw calibration from singleton hashes.",
    val_partition_seed=20261228,
    high="Top quartile of soft overlap per detector and pool, ID ties. High scores may indicate confidence, not calibrated probabilities.",
)


def main():
    if (U / "plan.done").exists():
        verify(U / "plan.done")
        check(read(U / "design.json") == SPEC, "changed protocol")
        return
    if not (U / "source.json").exists():
        check(sha(SOURCE) == HASHES["public"], "wrong public Medium file")
        write(
            U / "source.json",
            dict(
                folder=SPEC["url"],
                file_id=SPEC["file"],
                url="https://drive.usercontent.google.com/download?id="
                + SPEC["file"]
                + "&export=download&confirm=t",
                filename=SOURCE.name,
                size=SOURCE.stat().st_size,
                sha256=HASHES["public"],
            ),
        )
    source = read(U / "source.json")
    check(
        source["file_id"] == SPEC["file"] and source["sha256"] == HASHES["public"],
        "wrong source",
    )
    for name, path in WEIGHTS.items():
        check(sha(path) == HASHES[name], name)
    old = read(C / "prepare.done")["sha256"]
    paths = [U / "source.json", *WEIGHTS.values()]
    for s in ("gp", "val"):
        for ext in ("jpgs", "csv"):
            p = D / f"{s}.{ext}"
            check(sha(p) == old[str(p.relative_to(R))], "input drift")
            paths.append(p)
    val = readrows(D / "val.csv")
    check(len(val) == 10000, "val count")
    for col in ("id", "sha256"):
        v = set(a[col] for a in val)
        check(
            len(v) == (10000 if col == "id" else 9998), "unexpected val identity count"
        )
        for name in ("gp", "train"):
            check(
                not v.intersection(x[col] for x in readrows(D / f"{name}.csv")),
                "overlap",
            )
    counts = Counter(r["sha256"] for r in val)
    unique = [i for i, r in enumerate(val) if counts[r["sha256"]] == 1]
    check(len(unique) == 9996, "unexpected duplicates")
    cal = set(
        np.random.default_rng(SPEC["val_partition_seed"]).permutation(unique)[:2000]
    )
    check(
        not {val[i]["sha256"] for i in cal}.intersection(
            r["sha256"] for i, r in enumerate(val) if i not in cal
        ),
        "calibration leakage",
    )
    rows(
        U / "partition.csv",
        (
            dict(
                id=r["id"],
                sha256=r["sha256"],
                position=i,
                role="cal" if i in cal else "eval",
            )
            for i, r in enumerate(val)
        ),
    )
    write(U / "design.json", SPEC)
    seal(
        U / "plan.done",
        paths + [U / "design.json", U / "partition.csv"],
        unix=time.time(),
    )


if __name__ == "__main__":
    main()
