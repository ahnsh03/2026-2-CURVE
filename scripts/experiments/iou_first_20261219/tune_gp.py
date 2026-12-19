"""Joint grid evaluation by sharing each input eigendecomposition over noise and task settings."""

from itertools import product

import numpy as np
from archive import check, read, sha
from dataset import csv_out, save_json
from iou_cv import (
    BASE,
    DATA,
    SpatialQualityGP,
    aggregate,
    cli,
    expand,
    matrix,
    order,
    prepare,
    run_pool,
    summarize,
)
from scipy.linalg import eigh
from scipy.stats import spearmanr

MODES = ("isotropic", "additive", "product", "additive_product")
LENGTHS = (1.0, 2.0, 4.0, 6.0, 8.0, 12.0)
NOISE = (0.001, 0.005, 0.02, 0.05, 0.1, 0.2)
CORR = (0.0, 0.25, 0.5, 0.75, 0.95)


def groups(spec):
    # A single interpretation per column irrespective of how a block was named.
    def tag(s):
        name = s.split(".")[-1]
        if s in ("N", "F", "meanNF", "x11", "x16", "x28") or "outside" in s or name == "d_ratio":
            return "drive"
        if s.startswith(("x", "mask.")):
            return "legacy_or_shape"
        if any(v in name for v in ("flip_", "shift_", "light_")):
            return "views"
        if name in (
            "luma",
            "texture",
            "spread",
            "shadow",
            "paint",
            "edge",
            "unsupported",
            "bright",
            "log_uncovered",
            "log_missed_paint",
        ):
            return "appearance"
        if "mass" in name or name in (
            "yellow",
            "log_stop",
            "density",
            "thick",
            "width",
            "slope",
            "jagged",
        ):
            return "shape"
        return "confidence"

    return [tag(c) for c in expand(spec)]


def config(spec, kernel_mode, length_multiplier, noise_variance, task_correlation):
    return dict(
        kernel_mode=kernel_mode,
        length_multiplier=float(length_multiplier),
        noise_variance=float(noise_variance),
        task_correlation=float(task_correlation),
        feature_groups=None if kernel_mode == "isotropic" else groups(spec),
    )


def shared_means(gp, y, x, pairs):
    """Exact U diag(lambda) U.T input covariance, new B and noise for each pair."""
    z = (y - gp.y_mean_) / gp.y_scale_
    corr = z.T @ z / len(z)
    np.fill_diagonal(corr, 1)
    tx = (x[:, gp.selected_] - gp.x_mean_) / gp.x_scale_ * gp.x_weight_
    cross_u = gp.kernel(tx, gp.X_) @ gp.input_eigenvectors_
    uz = gp.input_eigenvectors_.T @ z
    weights = []
    for noise, alpha in pairs:
        b, v = eigh((1 - alpha) * np.eye(len(corr)) + alpha * corr)
        scale = b / (gp.input_eigenvalues_[:, None] * b + noise)
        weights.append(((uz @ v) * scale) @ v.T)
    pred = (cross_u @ np.hstack(weights)).reshape(len(x), len(pairs), -1)
    return pred.transpose(1, 0, 2) * gp.y_scale_ + gp.y_mean_


def one(job):
    spec, mode, length, pairs = job
    stats = [dict() for _ in pairs]
    cfg = config(spec, mode, length, 0.02, 0.5)
    for m, (d, split) in DATA.items():
        x, y = matrix(d["cols"], spec), d["y"]
        for unit, partitions in split.items():
            oof = np.full((len(pairs), *y.shape), np.nan)
            for t, h in partitions:
                gp = SpatialQualityGP(**cfg).fit(x[t], y[t])
                oof[:, h] = shared_means(gp, y[t], x[h], pairs)
            for cache, pred in zip(stats, oof):
                cache[m, unit] = summarize(d, pred)
    return [
        dict(
            kernel_mode=mode,
            length_multiplier=length,
            noise_variance=nv,
            task_correlation=tc,
            **aggregate(spec, cache),
        )
        for (nv, tc), cache in zip(pairs, stats)
    ]


def interior(grid, val, geometric=False):
    j = grid.index(val)
    adj = grid[max(0, j - 1) : j + 2]
    return sorted({val, *(float(np.sqrt(v * val)) if geometric else (v + val) / 2 for v in adj)})


def parameters(row):
    return config(row["spec"], *(row[k] for k in BASE))


def confirm(row):
    spec = row["spec"]
    stats = {}
    details = []
    for m, (d, split) in DATA.items():
        x, y = matrix(d["cols"], spec), d["y"]
        for unit, partitions in split.items():
            oof = np.empty_like(y)
            sd = np.empty(len(y))
            for t, h in partitions:
                gp = SpatialQualityGP(**parameters(row)).fit(x[t], y[t])
                pred, cov = gp.predict(x[h])
                oof[h] = pred
                sd[h] = np.sqrt(cov[:, 0, 0])
            stats[m, unit] = summarize(d, oof)
            err = abs(y[:, 0] - oof[:, 0].clip(0, 1))
            details.append(
                dict(
                    parent=m,
                    split=unit,
                    **stats[m, unit],
                    rho_sd_abs=spearmanr(sd, err).statistic,
                    coverage90=(err <= 1.6448536269514722 * sd).mean(),
                )
            )
    checked = aggregate(spec, stats)
    for k in ("mae", "rmse", "near", "off", "far"):
        np.testing.assert_allclose(checked[k], row[k], rtol=0, atol=2e-10)
    return details


def search(source, work, args):
    r = args.report
    shortlist = read(r / "shortlist.json")
    check(shortlist["protocol"] == source.digest, "fit protocol")
    specs = shortlist["specs"]
    prepare(source, work)
    jobs = [
        (s, k, length, list(product(NOISE, CORR))) for s, k, length in product(specs, MODES, LENGTHS)
    ]
    rows = []
    for cycle in range(2):
        for batch in run_pool(one, jobs, args.workers):
            rows.extend(dict(cycle=cycle, **row) for row in batch)
        rows.sort(key=order)
        print("best", cycle, rows[0], flush=True)
        if cycle == 0:
            jobs = []
            for spec in specs:
                b = next(row for row in rows if row["spec"] == spec)
                nv, tc = b["noise_variance"], b["task_correlation"]
                pairs = list(product(interior(NOISE, nv, True), interior(CORR, tc)))
                for length in interior(LENGTHS, b["length_multiplier"]):
                    subset = [p for p in pairs if length != b["length_multiplier"] or p != (nv, tc)]
                    jobs.append((spec, b["kernel_mode"], length, subset))
    audit = []
    winners = []
    for s in specs:
        b = next(row for row in rows if row["spec"] == s)
        base = next(
            row for row in rows if row["spec"] == s and all(row[k] == v for k, v in BASE.items())
        )
        for name, item in [("baseline", base), ("optimized", b)]:
            audit.extend(dict(spec=s, setting=name, **v) for v in confirm(item))
        winners.append(dict(spec=s, params=parameters(b), mae=b["mae"]))
    winners.sort(key=lambda v: v["mae"])
    csv_out(r / "gp_search.csv", rows)
    csv_out(r / "gp_checks.csv", audit)
    save_json(
        r / "model.json",
        dict(
            shortlist=sha(r / "shortlist.json"),
            candidates=winners,
            selected=winners[0],
            columns=list(expand(winners[0]["spec"])),
            count=len(rows),
        ),
    )


if __name__ == "__main__":
    search(*cli(__doc__))
