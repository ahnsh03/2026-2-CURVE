"""Lock the question and sample from the unused image pool. No label reads."""

import os
import time
import zipfile
from pathlib import Path

import numpy as np
from bddio import (
    C,
    D,
    G,
    M,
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

H = R / "11_role"
NEW = "role10k"
SPLITS = ("gp", NEW, "val")
TESTS = SPLITS[1:]
EXCLUDE = ("train", "dev", "qa", "gp", "val", "holdout", "gridtest")
CP = M / "BDD-B0-s15000.pt"
SEEDS = (42, 43, 44)
PLAN = dict(
    purpose="Predict whole-frame lane IoU and find low-IoU frames on BDD100K with no evaluation labels at ranking time.",
    detector="BDD-B0 frozen at 15000 steps. 640x360 full frame, authors' binary masks >1, nearest.",
    checkpoint="1184e10722151e8919aa78e8c30b7b252473ca738639754070dc5cd2b91634bc",
    primary=NEW,
    size=10000,
    sample_seed=20261224,
    exclude_by_id_and_jpeg_sha256=list(EXCLUDE),
    secondary="Existing val 10000 (already examined, thinner masks). Never combine scores.",
    training="Same GP IDs as previous grid arms. First 1400 per seed before excluding undefined IoU. Train-only standardization and calibration.",
    seeds=list(SEEDS),
    quality="Whole-frame binary IoU, unweighted MAE and Spearman on defined frames. Both empty undefined. Do not screen before ranking.",
    review="IoU < 0.25. Lowest 20% by estimated quality, ties by ID. Both empty stay in budget, no hit. Average metrics over fits.",
    comparisons=[
        "Random expectation",
        "ascending mask area",
        "ascending soft overlap (confidence)",
        "descending binary entropy",
        "train median (MAE only)",
        "monotone calibrated confidence",
        "confidence GP",
        "global11",
        "grid55",
        "pca23",
        "role35",
        "relation44",
        "relation44 fitted shared length",
        "relation44 group ARD",
        "global11 individual ARD",
        "relation44 individual ARD",
    ],
    features="Global11 plus 6 context (sky brightness, saturation, highlights, second band contrast, edge, lane area); rows 3/4 each 9 (mass, soft overlap, contrast and uncovered road paint per side, row road disagreement). Add 9 relations (vertical mass, confidence and uncovered paint, left/right mass and confidence per road band, row coverage and tiny components).",
    groups=["whole", "context", "row3", "row4", "relations"],
    kernel="Exact Matern 3/2 GP, fixed standardized noise variance 0.05, default length 2.8*sqrt(d). Optimize log length ratios by training marginal likelihood with N(0,1) regularization, [0.1,10]. Fixed max 80 L-BFGS-B iterations. No validation tuning.",
    tests="Primary contrasts group ARD vs global11, role35 vs global11, relation44 vs role35, group ARD vs shared length, learned quality vs single confidence. Other comparisons descriptive. No winner-based reruns.",
    uncertainty="Paired bootstrap 2000 ID resamples, re-rank at fixed budget, same draw for all methods and seeds. Percentile 95% CI, no adjustment for multiple comparisons or session dependence.",
    high_confidence="Secondary: top quartile of soft overlap within each evaluation pool, ties by ID, no labels. Inspect 20% within this subset. Also count errors recovered by the original global 20% within this cohort.",
    diagnostics="True labels and det20 metadata only after ranks. Time/weather/scene per-method global selection, error rates, selection fractions, conditional recovery. Report empty prediction separately.",
    deployment="offline only, no perception retraining, recording changes or slide edits",
)


def panel(*, all_unused=False):
    ids, hashes = set(), set()
    for split in EXCLUDE:
        source = readrows(D / f"{split}.csv")
        ids.update(x["id"] for x in source)
        hashes.update(x["sha256"] for x in source)
    unused = []
    for x in sorted(readrows(D / "train_all.csv"), key=lambda x: x["id"]):
        if x["id"] in ids or x["sha256"] in hashes:
            continue
        unused.append(x)
        hashes.add(x["sha256"])
        ids.add(x["id"])
    if all_unused:
        return unused, len(unused)
    order = np.random.default_rng(PLAN["sample_seed"]).permutation(len(unused))
    return [unused[j] for j in order[: PLAN["size"]]], len(unused)


def lock():
    H.mkdir(exist_ok=True)
    if (H / "plan.done").exists():
        verify(H / "plan.done")
        check(read(H / "design.json") == PLAN, "study changed")
        return
    check(
        sha(CP) == read(C / "trained.done")["model_sha"] == PLAN["checkpoint"],
        "wrong detector",
    )
    group, n = panel()
    check(len(group) == PLAN["size"], "not enough unused frames")
    image_file = H / f"{NEW}.jpgs"
    manifest = H / f"{NEW}.csv"
    with (
        zipfile.ZipFile(
            Path(os.environ["DATA"]) / "archives/bdd100k_images_100k.zip"
        ) as z,
        open(temp(image_file), "wb") as out,
    ):
        mapping = {
            Path(o.filename).stem: o
            for o in z.infolist()
            if o.filename.endswith(".jpg") and Path(o.filename).parent.name == "train"
        }
        for x in sorted(group, key=lambda a: mapping[a["id"]].header_offset):
            b = z.read(mapping[x["id"]])
            check(len(b) == int(x["size"]) and digest(b) == x["sha256"], "RGB drift")
            x["offset"] = out.tell()
            out.write(b)
    temp(image_file).replace(image_file)
    rows(manifest, group)
    write(H / "design.json", PLAN)
    sources = [
        CP,
        C / "trained.done",
        D / "train_all.csv",
        D / "sources.json",
        G / "gp_labels.npz",
    ]
    sources += [D / f"{s}.csv" for s in EXCLUDE]
    sources += [G / f"gp1400_s{s}.json" for s in SEEDS]
    seal(
        H / "plan.done",
        [H / "design.json", manifest, image_file, *sources],
        eligible=n,
        unix=time.time(),
    )
    print(n, "eligible,", len(group), "frozen JPEGs; SHA256", sha(manifest))


if __name__ == "__main__":
    lock()
