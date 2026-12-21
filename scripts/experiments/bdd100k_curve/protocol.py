"""Declare the design independently of BDD validation outcomes."""

import json

from bddio import BUDGETS, ROI, SEED, SEEDS, SIZES, STEPS, C, N, check, read, sha, write

from quality_estimation.gp22_features import COLUMNS
from quality_estimation.spatial_features import SpatialProfile

KEEP = [i for i, k in enumerate(COLUMNS) if k not in ("near.log_stop", "near.yellow")]
FEATURES = [COLUMNS[i] for i in KEEP]
MORAI_SHA = "b4257ffacbfbfd9a2018bb82c72f9a97902f388aeab68c45cecb3abf054f2308"
RECIPE = dict(
    study="20261221-realworld",
    seed=SEED,
    qa=32,
    dev=2000,
    gp_pool=5000,
    label_source="TwinLiteNet+ authors ll_seg_annotations and da_seg_annotations, grayscale > 1",
    input="JPEG BGR to RGB 640x360 LINEAR, padding 114 top+bottom 12, /255. GT nearest. Full field.",
    dataset="train roles mutually exclusive, eligible val IDs in image and lane archive. No test.",
    model="BDD-B0",
    initialization="scratch",
    network="TwinLiteNet+ Medium",
    upstream="90f1b8695ae311d5123b05f8534b2e11e42499d2",
    steps=STEPS,
    train=N,
    batch=8,
    lr=0.0005,
    warmup=200,
    weight_decay=0.0001,
    clip_grad=5,
    optimizer="fused AdamW, cosine after warmup",
    augmentation="none",
    criterion="MaskedTwinLiteLoss defaults, binary drivable and lane, valid rows [12:372]",
    checkpoints=[5000, 10000, 15000],
    primary_step=15000,
    profile=SpatialProfile.load().version,
    roi=sha(ROI),
    features=FEATURES,
    regressor="BDD-GP20 single output Matern 3/2, length_multiplier 2.8, noise 0.05",
    primary=dict(
        n=1400,
        seed=42,
        budget=20,
        measure="important proxy precision vs random expectation; report recall/lift, Entropy comparison",
    ),
    iou="per frame strict union; NA for both empty; remain ranked",
    low="IoU < 0.25",
    important="1px square tolerance. near GT>=200 & recall<0.80 OR near pred>=50 & precision<0.80 OR upper+hood pred>=100 & precision<0.80",
    rank="ascending GP mean clipped to [0,1], descending average binary entropy in nats, ID ties",
    spatial_extra="same image vectors and train labels, joint targets IoU, near, far, off, rank by utility w=1,.25,.5, no MORAI cutoff on BDD",
    transfer="fixed GP22, GP-R3, standard press gate and mean separately. No BDD fitting.",
    morai=MORAI_SHA,
    sizes=SIZES,
    seeds=SEEDS,
    random_draws=1000,
    bootstrap=2000,
    ci="paired resampling by original video ID, fixed prediction scores, recompute selection, expected random",
    budgets=BUDGETS,
)
if __name__ == "__main__":
    p = C / "experiment.json"
    if not p.exists():
        write(p, RECIPE)
    check(read(p) == json.loads(json.dumps(RECIPE)), "frozen experiment differs")
    print(sha(p))
