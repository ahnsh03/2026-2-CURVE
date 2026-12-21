"""Rebuild GP training targets per checkpoint and rank before GT access."""

import time
from pathlib import Path

import numpy as np
from bddio import C, D, F, G, R, check, read, readrows, rows, save, seal, sha, verify
from role_gp import estimate, predict
from role_plan import SEEDS
from role_rank import order
from sklearn.isotonic import IsotonicRegression
from stage_plan import PANEL, STEPS, T

M = T / "models"
LOOKUP = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
    axis=1, dtype=np.uint8
)


def data(split, truth=None):
    marker = verify(T / "features" / f"{split}.done")
    check(
        marker["code"] == sha(Path(__file__).with_name("stage_features.py")),
        "GPU version",
    )
    check(marker["weights"] == sha(C / "trained.done"), "checkpoints")
    accum = []
    start = 0
    for name in marker["sha256"]:
        with np.load(R / name) as part:
            ids = part["ids"]
            end = start + len(ids)
            out = {"ids": ids}
            if split == "gp":
                with np.load(F / "gp" / f"{start:05}.npz") as ref:
                    for k, reference in [("ids", "ids"), ("p15000", "masks")]:
                        np.testing.assert_array_equal(part[k], ref[reference])
                with np.load(F / "grid_gp" / f"{start:05}.npz") as ref:
                    np.testing.assert_array_equal(part["x15000"], ref["global11"])
            for step in STEPS:
                x = part[f"x{step}"]
                out[f"x{step}"] = x
                if truth is not None:
                    y = truth[start:end]
                    p = part[f"p{step}"]
                    tp = LOOKUP[p & y].sum(1, dtype=np.int64)
                    n = LOOKUP[p].sum(1, dtype=np.int64)
                    g = LOOKUP[y].sum(1, dtype=np.int64)
                    u = n + g - tp
                    np.testing.assert_allclose(np.log1p(n / 80), x[:, 3], atol=1.0e-6)
                    out.update(
                        {
                            f"iou{step}": np.divide(
                                tp, u, out=np.full(len(tp), np.nan), where=u > 0
                            ),
                            f"tp{step}": tp,
                            f"fp{step}": n - tp,
                            f"fn{step}": g - tp,
                        }
                    )
            accum.append(out)
            start = end
    a = {k: np.concatenate([o[k] for o in accum]) for k in accum[0]}
    path = (D if split == "gp" else T) / f"{split}.csv"
    np.testing.assert_array_equal(a["ids"], [v["id"] for v in readrows(path)])
    return a


def training():
    check(
        sha(D / "gp_labels.npz")
        == read(C / "prepare.done")["sha256"]["01_dataset/gp_labels.npz"],
        "GP masks",
    )
    with np.load(D / "gp_labels.npz") as v:
        train = data("gp", v["lane"])
    with np.load(G / "gp_labels.npz") as v:
        np.testing.assert_array_equal(train["ids"], v["ids"])
        np.testing.assert_array_equal(train["iou15000"], v["iou"])
    M.mkdir(exist_ok=True)
    out = []
    records = []
    for step in STEPS:
        x = train[f"x{step}"]
        y = train[f"iou{step}"]
        for seed in SEEDS:
            original = np.random.default_rng(seed).permutation(len(y))[:1400]
            ix = original[np.isfinite(y[original])]
            ids = train["ids"][ix]
            if step == 15000:
                np.testing.assert_array_equal(
                    ids, read(G / f"gp1400_s{seed}.json")["training_ids"]
                )
            pars, _ = estimate(x[ix], y[ix])
            iso = IsotonicRegression(out_of_bounds="clip").fit(x[ix, 4], y[ix])
            filename = M / f"{step}_{seed}.npz"
            save(
                filename,
                **pars,
                ids=ids,
                x=iso.X_thresholds_,
                y=iso.y_thresholds_,
                draw=train["ids"][original],
            )
            out.append(filename)
            records.append(
                dict(
                    step=step,
                    seed=seed,
                    candidates=1400,
                    defined=len(ix),
                    sha256=sha(filename),
                )
            )
    rows(T / "fits.csv", records)
    return out + [T / "fits.csv"]


def rank(replay=False):
    if not replay and (T / "rank.done").exists():
        verify(T / "rank.done")
        return
    verify(T / "plan.done")
    if not replay:
        check(not (T / "truth.npz").exists(), "already scored")
        fits = training()
    else:
        verify(T / "rank.done")
    held = data(PANEL)
    out = {"ids": held["ids"]}
    for step in STEPS:
        x = held[f"x{step}"]
        out[f"high_{step}"] = order(-x[:, 4], held["ids"]) <= len(x) // 4
        scores = {"area": x[:, 3], "confidence": x[:, 4]}
        for seed in SEEDS:
            with np.load(M / f"{step}_{seed}.npz") as f:
                check(not set(f["ids"]).intersection(out["ids"]), "overlap")
                scores[f"isotonic_{seed}"] = np.interp(x[:, 4], f["x"], f["y"])
                scores[f"matched_{seed}"] = predict(dict(f), x)
            with np.load(M / f"5000_{seed}.npz") as early:
                scores[f"frozen_{seed}"] = predict(dict(early), x)
            if step == 5000:
                np.testing.assert_array_equal(
                    scores[f"matched_{seed}"], scores[f"frozen_{seed}"]
                )
        for m, values in scores.items():
            key = f"{step}_{m}"
            out[key] = values
            out["rank_" + key] = order(values, held["ids"])
        print("ranked", step, len(x), flush=True)
    path = T / "scores.npz"
    if replay:
        with np.load(path) as ref:
            for k, v in out.items():
                if v.dtype.kind == "f":
                    np.testing.assert_allclose(v, ref[k], atol=1e-11, rtol=0)
                else:
                    np.testing.assert_array_equal(v, ref[k])
        return
    save(path, **out)
    r = T / "ranks.csv"
    rows(
        r,
        (
            dict(id=i, **{k: v[j] for k, v in out.items() if k.startswith("rank_")})
            for j, i in enumerate(out["ids"])
        ),
    )
    seal(
        T / "rank.done",
        fits
        + [
            path,
            r,
            T / "plan.done",
            T / f"features/{PANEL}.done",
            T / "features/gp.done",
        ],
        unix=time.time(),
    )


if __name__ == "__main__":
    import sys

    rank("--replay" in sys.argv)
