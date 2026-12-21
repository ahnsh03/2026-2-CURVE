"""Per-image lane and review measurement. No targeting of a test-set error rate."""

import numpy as np
from bddio import C, D, R, check, read, readrows, roi, verify

from quality_estimation.tolerant_review import tolerant_statistics


def ratios(n, d):
    n, d = np.broadcast_arrays(np.asarray(n, float), np.asarray(d, float))
    return np.divide(n, d, out=np.full_like(n, np.nan), where=d != 0)


def flags(stats):
    g, h, p, q = stats[:, [6, 7]].sum(1).T
    far = stats[:, [4, 5]].sum(1).T
    _, _, u, v = stats[:, [0, 1, 2, 3, 8]].sum(1).T
    # Use integer cross-products for exact 0.8 boundary.
    return dict(
        near_gt=g,
        near_gt_hit=h,
        near_pred=p,
        near_pred_hit=q,
        off_pred=u,
        off_pred_hit=v,
        near_fn=(g >= 200) & (h * 5 < 4 * g),
        near_fp=(p >= 50) & (q * 5 < 4 * p),
        off_fp=(u >= 100) & (v * 5 < 4 * u),
        far=((far[0] >= 200) & (5 * far[1] < 4 * far[0]))
        | ((far[2] >= 50) & (5 * far[3] < 4 * far[2])),
    )


def score(pred, gt):
    check(
        pred.shape == gt.shape and pred.shape[1:] == (28800,), "unaligned packed lanes"
    )
    reg = roi()
    tps = np.zeros(len(gt), np.int64)
    stats = np.zeros((len(gt), 9, 4), np.int64)
    for i, (x, y) in enumerate(zip(pred, gt, strict=True)):
        a, b = [np.unpackbits(q).reshape(360, 640) for q in (x, y)]
        tps[i] = np.count_nonzero(a & b)
        stats[i] = tolerant_statistics(a, b, reg, 1)
    g, h, p, q = stats.sum(1).T
    values = flags(stats)
    values.update(
        tp=tps,
        fp=p - tps,
        fn=g - tps,
        gt=g,
        pred=p,
        iou=ratios(tps, g + p - tps),
        f1=ratios(2 * h * q, h * p + q * g),
        gt_match=h,
        pred_match=q,
    )
    values["f1"][(h * q == 0) & (p + g > 0)] = 0.0
    values["near"] = values["near_fn"] | values["near_fp"]
    values["event"] = values["near"] | values["off_fp"]
    values["low"] = values["iou"] < 0.25
    return values


def counts(s):
    g, p = s["gt"], s["pred"]
    return dict(
        n=len(g),
        valid=int(np.isfinite(s["iou"]).sum()),
        empty_both=int(((g == 0) & (p == 0)).sum()),
        empty_gt_only=int(((g == 0) & (p > 0)).sum()),
        empty_pred_only=int(((p == 0) & (g > 0)).sum()),
        mean_iou=float(np.nanmean(s["iou"])),
        pooled_iou=float(s["tp"].sum() / (g + p - s["tp"]).sum()),
        tol_f1=float(np.nanmean(s["f1"])),
        important=int(s["event"].sum()),
        low=int(s["low"].sum()),
    )


def load(split, want=("masks", "entropy", "x")):
    status = verify(C / (split + ".done"))
    role = {"transfer": "val", "transfer_gp": "gp", "transfer_qa": "qa"}.get(
        split, split
    )
    ordered = readrows(D / (role + ".csv"))
    pieces = {k: [] for k in ("ids", *want)}
    for k in status["sha256"]:
        with np.load(R / k) as z:
            check(str(z["model_sha"]) == status["model_sha"], "perception mismatch")
            if split in ("transfer", "transfer_gp", "transfer_qa"):
                from quality_estimation.gp22_features import COLUMNS

                check(tuple(z["columns"].tolist()) == COLUMNS, "wrong GP22 order")
            else:
                check(
                    z["columns"].tolist() == read(C / "experiment.json")["features"],
                    "column order",
                )
            for name in pieces:
                pieces[name].append(z[name])
    out = {n: np.concatenate(seq) for n, seq in pieces.items()}
    check(
        len(out["ids"]) == status["count"] == len(set(out["ids"]))
        and out["ids"].tolist() == [r["id"] for r in ordered],
        "inconsistent ids",
    )
    return out
