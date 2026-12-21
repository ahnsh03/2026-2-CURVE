"""Describe shift in annotation support and selected mask content. No rank changes."""

import cv2
import numpy as np
from bddio import A, B, C, D, check, readrows, rows, verify
from evaluate import get_scores


def mask_report(split):
    with np.load(D / (split + "_labels.npz")) as v:
        areas = v["support" if split == "val" else "lane_support"][:, :2]
        masks = v["lane"]
    inner = np.zeros(len(masks), int)
    for j, p in enumerate(masks):
        m = np.unpackbits(p).reshape(360, 640)
        inner[j] = cv2.countNonZero(cv2.erode(m, np.ones((3, 3), np.uint8)))
    raw, small = areas.T
    valid = small > 0
    return dict(
        split=split,
        n=len(valid),
        nonempty=valid.sum(),
        raw_median=np.median(raw),
        gt_median=np.median(small),
        gt_median_positive=np.median(small[valid]),
        disappeared=((raw > 0) & ~valid).sum(),
        retained_after_erosion=inner.sum() / small.sum(),
        median_fraction_interior=np.median(inner[valid] / small[valid]),
    )


def composition(group):
    verify(C / (group + "_evaluated.done"))
    z, o = get_scores(group)
    with np.load(A / (group + "_truth.npz")) as f:
        y = {k: f[k] for k in f.files}
    n = len(z["ids"])
    check(np.array_equal(z["ids"], y["ids"]), "score ID mismatch")
    o["All"] = np.arange(n)
    for name, ix in o.items():
        if name not in [
            "Entropy",
            "Random",
            "gp1400_s42",
            "GP22",
            "Spatial",
            "Gate",
            "All",
        ]:
            continue
        p = ix if name == "All" else ix[: n // 5]
        gt = y["gt"][p]
        pred = y["pred"][p]
        imp = y["event"][p]
        low = y["low"][p]
        yield dict(
            model=group,
            method=name,
            n=len(p),
            GT_empty=(gt == 0).sum(),
            prediction_empty=(pred == 0).sum(),
            both_empty=((gt + pred) == 0).sum(),
            GT_median=np.median(gt),
            prediction_median=np.median(pred),
            important=imp.sum(),
            strict_low=low.sum(),
            strict_low_without_event=(low & ~imp).sum(),
            event_without_strict_low=(imp & ~low).sum(),
            near_gt_below_200=(y["near_gt"][p] < 200).sum(),
            mean_estimate=(z["gp1400_s42" if group == "bdd" else "gp"][p]).mean(),
            mean_iou=np.nanmean(y["iou"][p]),
        )


if __name__ == "__main__":
    verify(C / "labels.done")
    rows(B / "mask_support.csv", map(mask_report, ["train", "dev", "gp", "val"]))
    rows(
        B / "selection_content.csv",
        (
            r
            for group in ["bdd", "transfer"]
            if (C / (group + "_evaluated.done")).exists()
            for r in composition(group)
        ),
    )
    for x in readrows(B / "mask_support.csv"):
        print(x)
