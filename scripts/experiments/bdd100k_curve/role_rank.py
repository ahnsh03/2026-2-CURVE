"""Rank all arms and freeze the arrays before reading new GT. Can replay after audit."""

import sys
import time

import numpy as np
from bddio import C, R, check, read, rows, save, seal, sha, verify
from role_fit import MODELS, OLD, M, features, inputs
from role_gp import predict
from role_plan import PLAN, SEEDS, TESTS, H

from quality_estimation.spatial_gp import SpatialQualityGP

FITTED = ["isotonic", *OLD, *MODELS]
DIRECT = ["area", "confidence", "entropy"]
RANKED = DIRECT + FITTED
DRAWS = [(m, s) for m in DIRECT for s in (0,)] + [(m, s) for m in FITTED for s in SEEDS]


def encode(method, seed):
    return f"{method}_{seed}" if seed else method


def original(method, seed, a, ids):
    tag = f"{method}_iou_{seed}"
    root = R / ("09_geometry" if method == "global11" else "10_grid") / "models"
    gp = SpatialQualityGP.load(root / (tag + ".npz"))
    check(str(gp.checkpoint_sha256_) == PLAN["checkpoint"], "checkpoint mismatch")
    x = a["global11"]
    if method == "grid55":
        x = np.column_stack([x, a["local"]])
    if method == "pca23":
        with np.load(root / (tag + "_pca.npz")) as p:
            np.testing.assert_array_equal(ids, p["ids"])
            proj = (a["local"] - p["mean"]) / p["sd"] @ p["basis"].T
        x = np.column_stack([x, proj])
    return gp.predict_mean(x)[:, 0].clip(0, 1)


def order(v, ids):
    check(np.isfinite(v).all() and len(np.unique(ids)) == len(ids), "bad ranking")
    return np.argsort(np.lexsort((ids, v))) + 1


def scores(a, split):
    ids = a["ids"]
    out = dict(
        ids=ids, area=a["area"], entropy=-a["entropy"], confidence=a["global11"][:, 4]
    )
    out["high"] = order(-out["confidence"], ids) <= len(ids) // 4
    previous = {m["name"]: m for m in read(R / "10_grid/models.json")}
    for seed in SEEDS:
        with np.load(M / f"calibration_{seed}.npz") as t:
            fit_ids = t["ids"]
            check(not set(fit_ids).intersection(ids), "training leakage")
            out[f"median_{seed}"] = np.full(len(ids), t["median"])
            out[f"isotonic_{seed}"] = np.interp(out["confidence"], t["x"], t["y"])
        for m in OLD:
            np.testing.assert_array_equal(fit_ids, previous[f"{m}_iou_{seed}"]["ids"])
            out[encode(m, seed)] = original(m, seed, a, fit_ids)
        for m in MODELS:
            x, _, names = inputs(a, m)
            with np.load(M / f"{m}_{seed}.npz") as f:
                np.testing.assert_array_equal(names, f["columns"])
                np.testing.assert_array_equal(fit_ids, f["ids"])
                out[encode(m, seed)] = predict(dict(f), x)
    for m, s in DRAWS:
        k = encode(m, s)
        out["rank_" + k] = order(out[k], ids)
    if split == "val":
        with np.load(R / "10_grid/val_scores.npz") as orig:
            np.testing.assert_array_equal(orig["ids"], ids)
            for m in OLD:
                for s in SEEDS:
                    k = f"{m}_iou_{s}"
                    np.testing.assert_allclose(out[encode(m, s)], orig[k], atol=1e-11)
                    np.testing.assert_array_equal(
                        out["rank_" + encode(m, s)], orig["rank_" + k]
                    )
            np.testing.assert_array_equal(out["rank_entropy"], orig["rank_Entropy"])
    return out


def rank(replay=False):
    if not replay and (H / "rank.done").exists():
        verify(H / "rank.done")
        return
    if not replay:
        check(
            not (H / "truth.done").exists() and not (H / "truth.npz").exists(),
            "labels already opened",
        )
    verify(H / "fits.done")
    verify(C / "grid_rank.done")
    artifacts = [H / "fits.done", C / "grid_rank.done"]
    for s in TESTS:
        a = features(s)
        out = scores(a, s)
        p = H / f"{s}_scores.npz"
        if replay:
            with np.load(p) as old:
                for k, x in out.items():
                    if x.dtype.kind == "f":
                        np.testing.assert_allclose(x, old[k], atol=1.0e-11, rtol=0)
                    else:
                        np.testing.assert_array_equal(x, old[k])
        else:
            save(p, **out)
            r = H / f"{s}_ranks.csv"
            keys = [k for k in out if k.startswith("rank_")]
            rows(
                r,
                (
                    dict(id=i, high=out["high"][j], **{k: out[k][j] for k in keys})
                    for j, i in enumerate(a["ids"])
                ),
            )
            artifacts.extend([p, r, H / "features" / (s + ".done")])
        print(
            "replayed" if replay else "ranked", s, len(a["ids"]), len(DRAWS), flush=True
        )
    if not replay:
        seal(
            H / "rank.done", artifacts, unix=time.time(), design=sha(H / "design.json")
        )


if __name__ == "__main__":
    rank("--replay" in sys.argv)
