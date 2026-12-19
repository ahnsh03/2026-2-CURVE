"""Diagnostics only. Inspect residuals by true IoU and group without any new rankings."""

import numpy as np
from dataset import csv_out
from evaluate_locked import join, panels
from iou_cv import cli
from sources import FOUR


def profile(source, work, args):
    data = panels(source, work, args)
    rows = []
    keys = (
        "single",
        "with_NF",
        "multi",
        "cv_first",
        "stage1",
        "stage2",
        "stage3",
        "threshold",
        "iou_only",
        "with_NF_policy",
    )
    for group, children in [
        ("CUM", ("R1", "R2", "R3")),
        ("TN", ("TN",)),
        ("FIXED", ["fixed_" + p for p in FOUR]),
    ]:
        d = join([data[n][0] for n in children])
        y = d["y"][:, 0]
        categories = np.select(
            [~np.isfinite(y), y == 0, y < 0.25, y < 0.50, y < 0.75],
            ["undefined", "0", "(0;0.25)", "[0.25;0.5)", "[0.5;0.75)"],
            default="[0.75;1]",
        )
        for key in keys:
            z = join([data[n][1][key] for n in children])
            picked = z["pos"] < z["size"] // 5
            for by, arr in (("iou", categories), ("period", d["period"]), ("group", d["group"])):
                for item in np.unique(arr):
                    mask = arr == item
                    valid = mask & np.isfinite(y)
                    delta = z["mu"][valid] - y[valid]
                    rows.append(
                        dict(
                            panel=group,
                            model=key,
                            by=by,
                            value=item,
                            n=mask.sum(),
                            defined=valid.sum(),
                            reviewed=(mask & picked).sum(),
                            critical=(mask & d["critical"]).sum(),
                            found=(mask & d["critical"] & picked).sum(),
                            mean_pred=z["mu"][mask].mean(),
                            bias=delta.mean() if len(delta) else "",
                            mae=abs(delta).mean() if len(delta) else "",
                            total_abs=abs(delta).sum(),
                        )
                    )
    csv_out(args.report / "profile.csv", rows)


if __name__ == "__main__":
    profile(*cli(__doc__))
