"""Session-paired differences of IoU MAE in fixed target ranges. No new rankings."""

from collections import defaultdict

import numpy as np
from archive import check
from dataset import archived_labels, csv_out
from iou_cv import cli
from paired_sessions import REPEATS
from score22 import verify


def tail_deltas(source, work, args):
    groups = verify(source, args)
    stats = defaultdict(list)
    for i, ((parent, role), records) in enumerate(groups.items()):
        rows = source.rows(role)
        y = archived_labels(source, parent, role, len(rows))[0][:, 0]
        fixed = role == "fixed_test"
        panels = ["fixed_" + parent, "FIXED"] if fixed else (["TN"] if role == "TN" else [role, "CUM"])
        keys, idx = np.unique([r["session"] for r in rows], return_inverse=True)
        rng = np.random.default_rng(20261220 if fixed else 20261221 + i)
        n = len(keys)
        draws = rng.multinomial(n, np.full(n, 1 / n), size=REPEATS)
        draws = np.vstack([np.ones(n, dtype=int), draws]).astype(float)
        errors = {}
        for kind in ("base", "match_random", "selected"):
            name = records[kind + "__original"]["moments"]
            with np.load(args.out / parent / f"{role}-{name}-moments.npz") as f:
                errors[kind] = abs(f["mean"][:, 0].clip(0, 1) - y)
        for band, mask in [
            ("zero", y == 0),
            ("under25", y < 0.25),
            ("rest", y >= 0.25),
            ("all", np.isfinite(y)),
        ]:

            def sums(w):
                return draws @ np.bincount(idx[mask], weights=w[mask], minlength=n)

            counts = sums(np.ones(len(y)))
            sa = sums(errors["selected"])
            for control in ("base", "match_random"):
                sb = sums(errors[control])
                block = np.stack([counts, sa, sb])
                for panel in panels:
                    stats[panel, band, control].append(block)
    rows = []
    for (panel, band, control), parts in stats.items():
        count, curr, ref = sum(parts)
        if count[0] == 0:
            continue
        ok = count > 0
        delta = (curr[ok] - ref[ok]) / count[ok]
        check(len(delta) > 1, panel)
        lo, hi = np.quantile(delta[1:], [0.025, 0.975])
        rows.append(
            dict(
                panel=panel,
                band=band,
                reference=control,
                n=int(count[0]),
                mae=curr[0] / count[0],
                ref_mae=ref[0] / count[0],
                delta=delta[0],
                lo=lo,
                hi=hi,
                draws=len(delta) - 1,
            )
        )
    csv_out(args.report / "tails.csv", rows)


if __name__ == "__main__":
    tail_deltas(*cli(__doc__))
