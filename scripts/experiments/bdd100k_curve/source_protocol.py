"""Source-only calibration. Held-out outcomes are reused for diagnostics, not a new test."""

import time
from bddio import D, R, check, read, readrows, seal, verify, write
from medium_plan import U, HASHES
from review_plan import Q, SEEDS

SRC = R / "26_source"
REPLICATIONS = 100
SPEC = dict(
    aim="Do low-IoU and spatial review models work when no target-side calibration is allowed?",
    status="Predeclared extension for the full split. The same val results have been studied before. Never claim unopened test data.",
    detector=HASHES,
    source="Reuse the 5000-photo train GP pool disjoint from BDD-B0 training and val by ID and exact JPEG. The public detector training list is unknown, so generalization from its train predictions must be checked.",
    validation="Fixed 10000 val, all 625 16-image batches, no GP trained on val. Select 2000 in one global order. Labels and tags of evaluation images are read only by scoring. Same author masks, include both-empty in budget, exclude from numeric IoU, assign zero utility in low detection.",
    methods="Confidence, entropy, GP11 for IoU; GP11/GP18 and logistic18 for low IoU<.25, GP18 and logistic18 for spatial proxy. Confidence and GP18 also ranked with a source-only mass guard. No weather inputs. Fixed seed 42-44 matching study 13. Repeat using 100 fixed additional draws from source as sensitivity. Use all results.",
    primary="Precision and recall at 20% for low IoU. Count full misses separately. Additional endpoint: 1-px near/off-region event. Paired bootstrap within ID-prefix and duplicate groups, fixed scores across 3 seeds, exact budget on each resample, 2000 draws.",
    seeds=list(SEEDS),
    additional=REPLICATIONS,
    first_seed=326501,
)


def main():
    SRC.mkdir(exist_ok=True)
    (SRC / "features").mkdir(exist_ok=True)
    if (SRC / "plan.done").exists():
        verify(SRC / "plan.done")
        check(read(SRC / "design.json") == SPEC, "changed source design")
        return
    verify(Q / "verify.done")
    verify(U / "train.done")
    gp = readrows(D / "gp.csv")
    check(len(gp) == 5000, "source count")
    for col in ("id", "sha256"):
        a = set(x[col] for x in gp)
        check(len(a) == 5000, "duplicate source")
        for split in ("val", "train"):
            check(
                a.isdisjoint(x[col] for x in readrows(D / (split + ".csv"))),
                "pool overlap",
            )
    write(SRC / "design.json", SPEC)
    seal(
        SRC / "plan.done",
        [
            SRC / "design.json",
            Q / "gp_inputs.done",
            Q / "val_inputs.done",
            U / "train.done",
            D / "gp.csv",
            D / "val.csv",
        ],
        unix=time.time(),
    )


if __name__ == "__main__":
    main()
