"""Seal the four archived configurations first, then the new ones, before candidate GT."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from archive import Archive, PARENTS, check, read, sha
from study import (
    POLICIES,
    REFERENCE,
    VARIANTS,
    design,
    fit,
    inputs,
    original_selection,
    score,
    thresholds,
)
from quality_estimation.spatial_gp import SpatialQualityGP


def rotate(z):
    out = z.copy()
    n, f = z[:, -2:].T
    out[:, -2] = (n + f) / np.sqrt(2)
    out[:, -1] = (n - f) / np.sqrt(2)
    return out


class RotatedGP(SpatialQualityGP):
    """fit and predict both call kernel *after* standardizing. Never fit on u,v."""

    def kernel(self, a, b):
        return super().kernel(rotate(a), rotate(b))


def standardize(gp, x):
    return (x[:, gp.selected_] - gp.x_mean_) / gp.x_scale_ * gp.x_weight_


def geometry(original, data, group):
    """All train/train and candidate/train pairs, all four latent task marginals."""
    tx, x = [
        [design(data[split]["x"], group + mode, data[split]["values"]) for mode in ("-2", "-3")]
        for split in ("fit", "eval")
    ]
    y = data["fit"]["y"]
    a, b = [fit(original, t, y, "auto") for t in tx]
    c = fit(original, tx[0], y, "auto", RotatedGP)
    check(a.length_ == c.length_ == b.length_ and len(a.selected_) == tx[0].shape[1], group)
    t = [a.X_, b.X_, c.X_]
    test = [standardize(a, x[0]), standardize(b, x[1]), standardize(c, x[0])]
    gps = [a, b, c]
    result = []
    mean_a, cov_a = a.predict(x[0], observation=False)
    for j, kind in [(2, "A-C"), (1, "A-B")]:
        row = dict(group=group, comparison=kind, length=a.length_)
        transform = rotate if j == 2 else np.asarray
        for split, z in [("train", t), ("test", test)]:
            for label in ("distance", "kernel"):
                maximum = total = 0.0
                for off in range(0, len(z[0]), 512):
                    rows = slice(off, off + 512)
                    if label == "distance":
                        diff = cdist(z[0][rows], t[0]) - cdist(transform(z[j][rows]), transform(t[j]))
                    else:
                        diff = a.kernel(z[0][rows], t[0]) - gps[j].kernel(z[j][rows], t[j])
                    maximum = max(maximum, np.abs(diff).max())
                    total += np.abs(diff).sum()
                key = f"{split}_train_{label}"
                row[key + "_max"] = maximum
                row[key + "_mean"] = total / (len(z[0]) * len(t[0]))
        mean, cov = gps[j].predict(x[1 if j == 1 else 0], observation=False)
        for name, diff in (
            ("mean", mean - mean_a),
            ("latent_variance", np.diagonal(cov - cov_a, axis1=1, axis2=2)),
        ):
            row[name + "_max"] = np.abs(diff).max()
            row[name + "_mean"] = np.abs(diff).mean()
        if kind == "A-C":
            check(all(v < 1e-9 for k, v in row.items() if k.endswith("_max")), row)
        result.append(row)
    return result


def save_result(folder, parent, policy, variant, result):
    path = folder / f"{parent}-{policy}-{variant}.npz"
    with path.open("xb") as dest:
        np.savez(dest, **result)
    return path.name, sha(path)


def verify_seal(folder, phase):
    seal = read(folder / (phase + ".json"))
    for name, digest in seal["files"].items():
        check(sha(folder / name) == digest, name)
    return seal


def run(archive, work, phase):
    folder = work / "selections"
    folder.mkdir(exist_ok=True, parents=True)
    baseline = phase == "baseline"
    seal = dict(protocol=archive.digest, files={}, rounds={})
    if not baseline:
        prior = verify_seal(folder, "baseline")
        check(prior["protocol"] == archive.digest, phase)
        seal["baseline_sha256"] = sha(folder / "baseline.json")
    for parent in PARENTS:
        model, data = inputs(archive, parent, None if baseline else work / "maps")
        idx, mu, errors, rank = original_selection(archive, parent, data["eval"])
        status = seal["rounds"][parent] = {}
        if baseline:
            jobs = [("auto", v) for v in REFERENCE]
        else:
            status["limits"] = {k: float(v) for k, v in thresholds(data["fit"]["values"]).items()}
            status["maps"] = {s: d["timing"]["sha256"] for s, d in data.items()}
            jobs = [(p, v) for p in POLICIES for v in VARIANTS if p != "auto" or v not in REFERENCE]
        for policy, variant in jobs:
            result = score(model, data, variant, policy)
            if variant == "G1-1":
                np.testing.assert_array_equal(result["selected"], idx)
                np.testing.assert_array_equal(result["rank"], rank)
                np.testing.assert_allclose(result["mu"], mu, atol=1e-8, rtol=0)
                np.testing.assert_allclose(result["errors"], errors, atol=1e-8, rtol=0)
                with np.load(archive.bank / "selectors" / parent / "calibration.npz") as cal:
                    for key in ("reference", "interval"):
                        np.testing.assert_allclose(result[key], cal[key], atol=1e-8, rtol=0)
                status.update(
                    max_mu_delta=float(abs(mu - result["mu"]).max()),
                    max_error_delta=float(abs(errors - result["errors"]).max()),
                    exact_order=True,
                    exact_percentile=True,
                )
            name, digest = save_result(folder, parent, policy, variant, result)
            seal["files"][name] = digest
            print(
                name, "eligible", result["eligible"], "overlap", len(set(idx) & set(result["selected"]))
            )
        if not baseline:
            status["geometry"] = []
            for group in ("G1", "G2"):
                status["geometry"].extend(geometry(model, data, group))
                print(parent, group, "orthogonal equivalence OK")
    with (folder / (phase + ".json")).open("x") as dest:
        json.dump(seal, dest, indent=2, allow_nan=False)


def arguments(*phases):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--outputs", type=Path, default=Path("../outputs"))
    parser.add_argument("--work", type=Path, required=True)
    if phases:
        parser.add_argument("phase", choices=phases)
    else:
        parser.add_argument("--report", required=True, type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    args = arguments("baseline", "expand")
    run(Archive(args.runs, args.outputs), args.work, args.phase)
