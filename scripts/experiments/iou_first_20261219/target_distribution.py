"""Report pre-existing label composition. These counts do not change any membership."""

import numpy as np
from dataset import csv_out, training
from iou_cv import cli
from sources import FOUR


def distribution(source, work, args):
    rows = []
    for m in FOUR:
        _, _, parts = training(source, work, m, reserve=(m != "GP3"))
        for name, d in parts.items():
            y = d["y"][:, 0]
            rows.append(
                dict(
                    parent=m,
                    role=name,
                    n=len(y),
                    defined=np.isfinite(y).sum(),
                    zero=(y == 0).sum(),
                    positive_below_quarter=((y > 0) & (y < 0.25)).sum(),
                    below_half=(y < 0.5).sum(),
                    mean=np.nanmean(y),
                    critical=d["critical"].sum(),
                    n_sessions=len(np.unique(d["session"])),
                    n_roads=len(np.unique(d["road"])),
                )
            )
    csv_out(args.report / "target_distribution.csv", rows)


if __name__ == "__main__":
    distribution(*cli(__doc__))
