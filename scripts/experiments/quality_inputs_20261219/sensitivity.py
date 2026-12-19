"""Supplementary checks for route mix and true-IoU severity, after locking all reviews."""

import argparse
from pathlib import Path

import numpy as np
from archive import PARENTS, check
from assess import replicate
from blind import verify
from dataset import archived_labels, csv_out
from sources import EVAL, FOUR, setup

KEYS = ("old28", "base25", "single", "double", "small")
DRAW = 2000


def by_road(frames, report):
    # Resample the same road IDs across all CUM rounds. No pooling with the separate TN parent.
    population = np.unique(np.concatenate([d["road"] for d in frames]))
    rng = np.random.default_rng(20261220)
    draws = rng.multinomial(len(population), np.full(len(population), 1 / len(population)), size=DRAW)
    valid_n = 0
    hits = np.zeros((DRAW, len(KEYS)))
    abs_error = np.zeros_like(hits)
    raw = np.zeros((len(population), 6))
    for d in frames:
        inv = np.searchsorted(population, d["road"])
        valid = np.isfinite(d["y"])
        y = d["y"]
        valid_n += valid.sum()
        abs_diff = abs(d["mu"][valid] - y[valid, None])
        for i in range(0, DRAW, 20):
            mask = slice(i, i + 20)
            w = draws[mask][:, inv].astype(np.int16)
            check(np.all(w.sum(1) > 0), "road resampling")
            for j, k in enumerate(KEYS):
                hits[mask, j] += replicate(w, d["orders"][k], d["critical"], 3000)
            err = w[:, valid].astype(float) @ abs_diff / w[:, valid].sum(1)[:, None]
            abs_error[mask] += err * valid.sum()
        hit_delta = (d["pick"][:, 2].astype(int) - d["pick"][:, 1]) * d["critical"]
        for j, v in enumerate(
            (np.ones(len(inv)), valid, d["critical"], hit_delta, d["pick"][:, 2], d["pick"][:, 1])
        ):
            raw[:, j] += np.bincount(inv, weights=v, minlength=len(population))
    table = []
    for j, k in enumerate(KEYS[2:], 2):
        for ref in (0, 1):
            lo, med, hi = np.percentile(hits[:, j] - hits[:, ref], [2.5, 50, 97.5])
            low, mid, high = np.percentile(
                (abs_error[:, j] - abs_error[:, ref]) / valid_n, [2.5, 50, 97.5]
            )
            table.append(
                dict(
                    model=k,
                    reference=KEYS[ref],
                    roads=len(population),
                    draws=DRAW,
                    found_p025=lo,
                    found_median=med,
                    found_p975=hi,
                    MAE_p025=low,
                    MAE_median=mid,
                    MAE_p975=high,
                )
            )
    csv_out(report / "road_bootstrap.csv", table)
    csv_out(
        report / "road_exchange.csv",
        [
            dict(
                road=road,
                n=int(n),
                defined=int(v),
                critical=int(c),
                delta_found=int(net),
                single_reviews=int(a),
                base25_reviews=int(b),
            )
            for road, (n, v, c, net, a, b) in zip(population, raw)
        ],
    )


def severity(d, role):
    y = d["y"]
    levels = np.select(
        [~np.isfinite(y), y == 0, y < 0.5, y < 0.7],
        ["undefined", "zero", "0_to_0.5", "0.5_to_0.7"],
        default="0.7_to_1",
    )
    for j, k in enumerate(KEYS):
        for level in ("undefined", "zero", "0_to_0.5", "0.5_to_0.7", "0.7_to_1"):
            idx = levels == level
            if not idx.any():
                continue
            mu = d["mu"][idx, j]
            crit = d["critical"][idx]
            a = d["pick"][idx, j]
            yield dict(
                round=role,
                model=k,
                band=level,
                n=idx.sum(),
                mean_prediction=mu.mean(),
                MAE=abs(mu - y[idx]).mean() if level != "undefined" else "",
                reviewed=a.sum(),
                selection_fraction=a.mean(),
                critical=crit.sum(),
                found=(crit & a).sum(),
            )


def assess(source, work, report):
    for m in FOUR:
        verify(source, work, m)
    rows = []
    frames = []
    for m, r in EVAL.items():
        numbers = {}
        mu = []
        chosen = []
        ids = source.rows(r)
        for k in KEYS:
            with np.load(work / "reviews" / r / (k + ".npz")) as z:
                numbers[k] = z["order"]
                mu.append(z["mu"])
                v = np.zeros(len(ids), bool)
                v[z["selected"]] = True
                chosen.append(v)
        y, _, flags = archived_labels(source, m, r, len(ids))
        d = dict(
            road=np.array([x["road"] for x in ids]),
            orders=numbers,
            mu=np.stack(mu, axis=1),
            pick=np.stack(chosen, axis=1),
            y=y[:, 0],
            critical=flags["critical"],
        )
        rows.extend(severity(d, r))
        if m in PARENTS:
            frames.append(d)
    all_data = {k: np.concatenate([v[k] for v in frames]) for k in ("mu", "pick", "y", "critical")}
    rows.extend(severity(all_data, "CUM"))
    csv_out(report / "severity.csv", rows)
    by_road(frames, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    source, work, args = setup(parser)
    assess(source, work, args.report)
