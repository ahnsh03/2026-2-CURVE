"""Second, disjoint confirmation of the frozen 11-feature recipe at three checkpoints."""

import os
import time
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
    temp,
    verify,
    write,
)
from role_plan import NEW, SEEDS, H, panel

T = R / "12_stage"
PANEL = "stage10k"
STEPS = (5000, 10000, 15000)
SPEC = dict(
    purpose="Secondary replication of global11 vs confidence across BDD-B0 snapshots and effect of refitting quality to a detector.",
    after="Following role10k, use fresh train IDs and hashes only. No weight changes to any lane detector.",
    n=10000,
    seed=20261226,
    steps=list(STEPS),
    seeds=list(SEEDS),
    gp="Same initial 1400 GP candidates per seed. Use each checkpoint's own full-frame IoU where defined. Keep default global11 GP length and noise.",
    comparison="Mask area, confidence, monotone calibrated confidence, global11 fitted to checkpoint, global11 from 5000 steps without refit, random expectation.",
    budget="20% of 10000 by ascending predicted IoU/score with ID tie-break. True IoU < 0.25. Both empty undefined but count in budget.",
    strata="Also test 20% WITHIN top 25% by detector confidence. This is conditional and outside the main list. Recompute cohort for each snapshot.",
    attribution="Same RGB and evaluation labels, error prevalence may change. Paired bootstrap of precision on fixed models, 2000 draws.",
)


def sample():
    prior = readrows(H / f"{NEW}.csv")
    ids = {v["id"] for v in prior}
    hashes = {v["sha256"] for v in prior}
    left, _ = panel(all_unused=True)
    pool = [r for r in left if r["id"] not in ids and r["sha256"] not in hashes]
    ix = np.random.default_rng(SPEC["seed"]).permutation(len(pool))[: SPEC["n"]]
    return [pool[j] for j in ix], len(pool)


def main():
    T.mkdir(exist_ok=True)
    if (T / "plan.done").exists():
        verify(T / "plan.done")
        check(read(T / "design.json") == SPEC, "changed confirmation")
        return
    verify(H / "plan.done")
    verify(C / "trained.done")
    rows_new, n = sample()
    check(len(rows_new) == SPEC["n"], "insufficient fresh data")
    image = T / f"{PANEL}.jpgs"
    with (
        zipfile.ZipFile(
            Path(os.environ["DATA"]) / "archives/bdd100k_images_100k.zip"
        ) as z,
        open(temp(image), "wb") as out,
    ):
        files = {
            Path(o.filename).stem: o
            for o in z.infolist()
            if o.filename.endswith(".jpg") and Path(o.filename).parent.name == "train"
        }
        for r in sorted(rows_new, key=lambda v: files[v["id"]].header_offset):
            b = z.read(files[r["id"]])
            check(digest(b) == r["sha256"] and len(b) == int(r["size"]), "RGB drift")
            r["offset"] = out.tell()
            out.write(b)
    temp(image).replace(image)
    manifest = T / f"{PANEL}.csv"
    rows(manifest, rows_new)
    write(T / "design.json", SPEC)
    seal(
        T / "plan.done",
        [
            image,
            manifest,
            T / "design.json",
            C / "trained.done",
            H / "plan.done",
            H / "intervals.done",
            D / "gp_labels.npz",
        ],
        eligible=n,
        unix=time.time(),
    )
    print(n, "eligible. New images", len(rows_new))


if __name__ == "__main__":
    main()
