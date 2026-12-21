"""Frozen BDD review protocol. Build a never-scored BDD-B0 test pool from JPEGs only."""

import os
import time
import zipfile
from pathlib import Path

import numpy as np
from bddio import (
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
from medium_plan import HASHES, U
from role_plan import NEW, H, panel
from stage_plan import PANEL, T

Q = R / "14_review"
FRESH = "fresh12960"
CASES = ("public_val", "b0_val", "b0_fresh")
SEEDS = (42, 43, 44)
SIZES = (50, 100, 250, 500, 1000, 1400)
THRESHOLD = 0.25
DIRECT = ("confidence", "entropy", "stability")
FITTED = (
    "isotonic",
    "gp11",
    "gp11_lcb",
    "gp11_event",
    "gp18_event",
    "gp24_event",
    "gp24",
    "logit18",
)
ONE = [
    "has_prediction",
    "log_soft_mass",
    "peak_prob",
    "log_near_threshold_mass",
    "road_fraction",
    "paint_on_road",
    "lane_entropy",
]
EXTRA = [
    "flip_iou",
    "min_gamma_iou",
    "mean_pixel_delta",
    "peak_alternate",
    "alternate_log_mass",
    "alt_votes",
]
SPEC = dict(
    goal="Which real-road scenes should be reviewed? No detector updates. Lock rankings before any fresh GT is accessed.",
    source="Author BDD100K binary masks. Resize bilinear >1. Original unperturbed prediction is always evaluated at 640x360. Use 16-image batch macro for detector and image IoU for GP.",
    models=HASHES,
    cases=list(CASES),
    seeds=list(SEEDS),
    sizes=list(SIZES),
    public_val="Reused official val. Fit solely within previous 2000 calibration IDs, test 8000; same for BDD-B0. Two duplicate JPEG pairs remain in test.",
    b0_fresh="Use BDD-B0 only. Sample 12960 of all remaining train images (12967) by RNG 20261229. No duplicate JPEG or ID with prior work. Match train GP pool 5000. Public detector may have seen train.",
    adjudication="Primary: gp18_event minus gp11 precision at same 20%, plus comparison to raw confidence, separately in public_val and new b0_fresh. B0 val for replication. Never pool detectors or label splits. Other contrasts exploratory.",
    labels="Low if original image IoU <0.25. Both empty undefined and excluded from IoU fits and MAE but count against review budget and have zero event utility. No weather/time GT input. ID ties. Evaluation tag audits after ranks are sealed.",
    budget="20% without prefilter or quota. Report random expectation, actual hits, precision, recall, lift, image MAE, bias, Spearman. Separately report global allocation by weather, time and scene. Focus empty predictions and nonempty strata. No threshold tuning.",
    draws="Same first k calibration images in each seeded permutation for all methods. Total labels include both-empty. Train standardization only. Exact Matern 3/2 fixed length 2.8 sqrt(d), noise 0.05. Fit 3 seeds.",
    methods=list(DIRECT + FITTED),
    features=ONE + EXTRA,
    direct="Lowest foreground soft overlap, largest mean binary pixel entropy, and lowest mean of flip IoU and min gamma IoU. Empty vs empty agreement=1.",
    quality="Raw confidence calibrated with isotonic; matched 11-feature GP mean and gp24 mean. LCB is clipped GP11 mean minus one latent sd. Numeric MAE only for IoU fits.",
    event="Regression on observed low event indicator including both-empty as 0. Order descending unbounded posterior means. No classification probability claim. Same kernel on 11,18,24. Train-z-scored logistic regression (C=1) on 18 features.",
    stability="3 additional detector passes: horizontal reversal then align, gamma 0.7, gamma 1.4 on RGB excluding padding. Auxiliary only. Original output unchanged.",
    robustness="Prioritize point estimates and paired bootstrap, 2000 same-ID resamples at fixed budget, conditional on fitted models. Prefix grouping sensitivity separately; a prefix does not establish a driving session.",
    secondary="Control for uncalibrated detector confidence. Learning curves 50 to 1400 for GP11, GP18 event and isotonic. Look at interval width versus residuals; estimate label acquisition by GP variance versus random on split-only labels. Describe env shift separately. No model search or retraining.",
)


def eligible():
    prior = readrows(H / f"{NEW}.csv") + readrows(T / f"{PANEL}.csv")
    seen = {r["id"] for r in prior}
    seen_sha = {r["sha256"] for r in prior}
    unused, _ = panel(all_unused=True)
    pool = [r for r in unused if r["id"] not in seen and r["sha256"] not in seen_sha]
    check(len(pool) == 12967, "wrong unused count")
    ix = np.random.default_rng(20261229).permutation(len(pool))[:12960]
    group = [pool[i] for i in ix]
    check(
        all(len({r[k] for r in group}) == len(group) for k in ("id", "sha256")),
        "duplicate",
    )
    return group


def main():
    Q.mkdir(exist_ok=True)
    if (Q / "plan.done").exists():
        verify(Q / "plan.done")
        check(read(Q / "design.json") == SPEC, "design changed")
        return
    verify(U / "plan.done")
    check(verify(U / "verify.done")["unix"] < time.time(), "previous study")
    group = eligible()
    write(Q / "design.json", SPEC)
    dest = Q / f"{FRESH}.jpgs"
    archive = Path(os.environ["DATA"]) / "archives/bdd100k_images_100k.zip"
    with zipfile.ZipFile(archive) as z, open(temp(dest), "wb") as out:
        mapping = {
            Path(t.filename).stem: t
            for t in z.infolist()
            if t.filename.endswith(".jpg") and Path(t.filename).parent.name == "train"
        }
        for v in sorted(group, key=lambda v: mapping[v["id"]].header_offset):
            b = z.read(mapping[v["id"]])
            check(
                len(b) == int(v["size"]) and digest(b) == v["sha256"], "image mismatch"
            )
            v["offset"] = out.tell()
            out.write(b)
    temp(dest).replace(dest)
    rows(Q / f"{FRESH}.csv", group)
    seal(
        Q / "plan.done",
        [
            Q / "design.json",
            Q / f"{FRESH}.csv",
            dest,
            U / "partition.csv",
            U / "plan.done",
            T / f"{PANEL}.csv",
            H / f"{NEW}.csv",
            D / "train_all.csv",
        ],
        unix=time.time(),
    )
    print("Locked", len(group), sha(Q / "design.json"), flush=True)


if __name__ == "__main__":
    main()
