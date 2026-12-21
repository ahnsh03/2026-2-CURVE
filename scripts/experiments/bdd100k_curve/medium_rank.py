"""Train separate matched GPs, freezing train-based scores before opening val calibration GT."""

import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from bddio import D, R, check, decode, read, readrows, save, seal, sha, verify
from geometry_design import SUBSET
from medium_plan import HASHES, MODELS, SEEDS, U
from role_gp import estimate, predict
from role_rank import order
from sklearn.isotonic import IsotonicRegression

ROOT = U / "features"
BITS = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
    1, dtype=np.uint8
)


def inputs(split):
    meta = verify(ROOT / (split + ".done"))
    check(meta["weights"] == HASHES, "model mismatch")
    ids = np.array([r["id"] for r in readrows(D / (split + ".csv"))])
    check(meta["rows"] == len(ids), "length")
    xs = {m: [] for m in MODELS}
    j = 0
    for f in sorted(meta["sha256"]):
        with np.load(R / f) as z:
            n = len(z["ids"])
            np.testing.assert_array_equal(ids[j : j + n], z["ids"])
            for m in MODELS:
                x = z["x_" + m]
                check(x.shape == (n, 11) and np.isfinite(x).all(), "bad features")
                xs[m].append(x)
            j += n
    check(j == len(ids), "missing inputs")
    return ids, {m: np.concatenate(v) for m, v in xs.items()}


def ground(ids, split):
    p = Path(os.environ["DATA"]) / "archives/ll_seg_annotations.zip"
    check(
        sha(p) == read(D / "sources.json")["ll_seg_annotations"]["sha256"],
        "masks changed",
    )
    gt = np.empty((len(ids), 28800), dtype=np.uint8)
    base = "bdd_lane_gt/" + ("train" if split == "gp" else "val") + "/"
    with zipfile.ZipFile(p) as z, ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [z.getinfo(base + v + ".png") for v in ids]

        def load(i):
            label = decode(z.read(tasks[i]), True)
            mask = cv2.resize(label, (640, 360), interpolation=cv2.INTER_LINEAR) > 1
            gt[i] = np.packbits(mask)

        seq = sorted(range(len(ids)), key=lambda i: tasks[i].header_offset)
        for start in range(0, len(ids), 256):
            list(pool.map(load, seq[start : start + 256]))
    return gt


def count(a):
    return BITS[a].sum(axis=1, dtype=np.int64)


def measure(split, indices, gt):
    # indices keep original dataset positions, strictly increasing.
    check(len(gt) == len(indices) and np.all(np.diff(indices) > 0), "order")
    out = {m: [] for m in MODELS}
    start = 0
    for f in sorted(read(ROOT / (split + ".done"))["sha256"]):
        with np.load(R / f) as z:
            end = start + len(z["ids"])
            a, b = np.searchsorted(indices, [start, end])
            if b > a:
                g = gt[a:b]
                support = count(g)
                for m in MODELS:
                    p = z["p_" + m][indices[a:b] - start]
                    tp = count(p & g)
                    out[m].append(np.column_stack([tp, count(p) - tp, support - tp]))
            start = end
    result = {m: np.concatenate(v) for m, v in out.items()}
    for t in result.values():
        check(
            len(t) == len(gt) and t.min() >= 0 and t.sum(1).max() <= 640 * 360, "counts"
        )
    return result


def overlap(t):
    den = t.sum(1)
    return np.divide(t[:, 0], den, where=den > 0, out=np.full(len(t), np.nan))


def fit_rank(kind, split, ids, x, selected, dst, idx):
    marker = U / (kind + ".done")
    if marker.exists():
        verify(marker)
        return
    test, features = dst
    check(not set(ids[selected]).intersection(test[idx]), "GP leak")
    gt = ground(ids[selected], split)
    tp = measure(split, selected, gt)
    paths = []
    for m in MODELS:
        y = overlap(tp[m])
        feats = x[m][selected]
        query = features[m][idx]
        score = dict(ids=test[idx], confidence=query[:, 4])
        for seed in SEEDS:
            draw = np.random.default_rng(seed).permutation(len(y))[:1400]
            fit_ix = draw[np.isfinite(y[draw])]
            fit, _ = estimate(feats[fit_ix], y[fit_ix])
            iso = IsotonicRegression(out_of_bounds="clip").fit(
                feats[fit_ix, 4], y[fit_ix]
            )
            score[f"isotonic_{seed}"] = iso.predict(query[:, 4])
            score[f"gp_{seed}"] = predict(fit, query)
            p = U / f"{kind}_{m}_{seed}.npz"
            save(
                p,
                **fit,
                ids=ids[selected[fit_ix]],
                indices=SUBSET,
                y=y[fit_ix],
                isoX=iso.X_thresholds_,
                isoY=iso.y_thresholds_,
                checkpoint=HASHES[m],
            )
            paths.append(p)
        for k in list(score):
            if k != "ids":
                score["rank_" + k] = order(score[k], test[idx])
        p = U / f"{kind}_{m}_scores.npz"
        save(p, **score)
        paths.append(p)
    seal(marker, paths, unix=time.time(), code=sha(Path(__file__)))
    print(kind, "frozen", len(idx), flush=True)


def main():
    verify(U / "plan.done")
    gp, x = inputs("gp")
    val = inputs("val")
    roles = readrows(U / "partition.csv")
    np.testing.assert_array_equal([r["id"] for r in roles], val[0])
    cal = np.array([r["role"] == "cal" for r in roles])
    check(cal.sum() == 2000 and len(cal) == 10000, "wrong partition")
    fit_rank("train", "gp", gp, x, np.arange(len(gp)), val, np.arange(len(cal)))
    verify(U / "train.done")
    fit_rank("cal", "val", *val, np.flatnonzero(cal), val, np.flatnonzero(~cal))
    verify(U / "cal.done")
    if not (U / "rank.done").exists():
        seal(
            U / "rank.done",
            [
                U / f
                for f in (
                    "train.done",
                    "cal.done",
                    "features/val.done",
                    "features/gp.done",
                    "plan.done",
                )
            ],
            unix=time.time(),
        )
    verify(U / "rank.done")


if __name__ == "__main__":
    main()
