"""File and feature profiles for the two sequential geometry checks."""

import sys

import geometry_design as spec
import numpy as np
from bddio import R, check, save
from protocol import FEATURES

GRID = "--grid" in sys.argv
H = R / "10_grid" if GRID else spec.H
HELD = "gridtest" if GRID else "holdout"
PHASE = "grid" if GRID else "geometry"
DESIGN = spec.GRID if GRID else spec.DESIGN
BRANCHES = spec.GRID["comparison"] if GRID else spec.BRANCHES
SHA = spec.DESIGN["sha"]

BASE = [
    FEATURES[i].replace("near.", "full.").replace("N", "full.disagreement")
    for i in spec.SUBSET
]
LOCAL = [
    f"r{r}c{c}.{v}"
    for r in range(1, 5)
    for c in range(1, 3)
    for v in ("luma", "log_mass", "soft", "contrast", "disagreement")
] + ["mass3-2", "mass4-3", "soft3-2", "soft4-3"]


def pca_params(x):
    mean = x.mean(0)
    sd = x.std(0)
    sd[sd < 1.0e-12] = 1.0
    _, s, vt = np.linalg.svd((x - mean) / sd, full_matrices=False)
    frac = (s[:12] ** 2).sum() / (s**2).sum()
    basis = vt[:12]
    basis *= np.sign(basis[np.arange(12), np.argmax(abs(basis), axis=1)])[:, None]
    check(
        np.isfinite(frac) and np.allclose(basis @ basis.T, np.eye(12), atol=1e-7),
        "invalid PCA",
    )
    return dict(mean=mean, sd=sd, basis=basis, explained=frac)


def build(branch, training, evals, ix, artifacts, name):
    if branch in ("fixed20", "nohood20", "global11"):
        return (
            (BASE if branch == "global11" else FEATURES),
            training[branch][ix],
            {k: v[branch] for k, v in evals.items()},
        )
    cols = LOCAL
    if branch == "pca23":
        pars = pca_params(training["local"][ix].astype(float))
        path = H / "models" / (name + "_pca.npz")
        save(path, **pars, ids=training["ids"][ix])
        artifacts.append(path)
        cols = [f"grid.pc{i + 1}" for i in range(12)]
        print(name, "PCA variance", float(pars["explained"]), flush=True)

    def project(source, indices):
        loc = source["local"][indices]
        if branch == "pca23":
            loc = ((loc - pars["mean"]) / pars["sd"]) @ pars["basis"].T
        x = np.column_stack((source["global11"][indices], loc))
        check(
            np.isfinite(x).all() and x.shape[1] == len(BASE) + len(cols),
            "matrix dimensions",
        )
        return x

    return (
        BASE + cols,
        project(training, ix),
        {s: project(d, slice(None)) for s, d in evals.items()},
    )
