"""Independently replay both checkpoints' per-frame counts, fitted ranks and 20% lists."""

import os
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
from bddio import D, R, check, read, readrows, rows, seal, sha, verify, write
from medium_plan import HASHES, MODELS, SEEDS, U
from medium_rank import inputs, overlap
from role_gp import predict


def recount(split, ids):
    src = Path(os.environ["DATA"]) / "archives" / "ll_seg_annotations.zip"
    check(
        sha(src) == read(D / "sources.json")["ll_seg_annotations"]["sha256"],
        "GT mismatch",
    )
    files = read(U / "features" / f"{split}.done")["sha256"]
    part = "train" if split == "gp" else "val"
    out = {m: [] for m in MODELS}
    i = 0
    with zipfile.ZipFile(src) as z:
        for f in sorted(files):
            with np.load(R / f) as a:
                pred = {
                    m: np.unpackbits(a["p_" + m], axis=1).reshape(-1, 360, 640)
                    for m in MODELS
                }
                np.testing.assert_array_equal(ids[i : i + len(a["ids"])], a["ids"])
                for j, name in enumerate(a["ids"]):
                    data = z.read(f"bdd_lane_gt/{part}/{name}.png")
                    gray = cv2.imdecode(
                        np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE
                    )
                    _, gt = cv2.threshold(
                        cv2.resize(gray, (640, 360)), 1, 1, cv2.THRESH_BINARY
                    )
                    for m in MODELS:
                        mask = pred[m][j]
                        tp = cv2.countNonZero(cv2.bitwise_and(mask, gt))
                        out[m].append(
                            [
                                tp,
                                cv2.countNonZero(cv2.subtract(mask, gt)),
                                cv2.countNonZero(cv2.subtract(gt, mask)),
                            ]
                        )
                    i += 1
    check(i == len(ids), "length")
    return {m: np.array(v) for m, v in out.items()}


def budget(row, ids, y, raw):
    s = int(row["seed"])
    key = row["method"] + (f"_{s}" if s else "")
    pick = np.arange(len(ids))
    if row["scope"] == "high":
        pick = np.lexsort((ids, -raw["confidence"]))[: len(ids) // 4]
    k = len(pick) // 5
    target = y[pick] < 0.25
    if key == "random":
        hits = k * target.mean()
    else:
        score = raw[key][pick]
        pos = np.lexsort((ids[pick], score))[:k]
        hits = target[pos].sum()
        np.testing.assert_allclose(
            float(row["mae"]), np.nanmean(abs(score - y[pick])), atol=1e-12
        )
    for field, value in (
        ("n", len(pick)),
        ("budget", k),
        ("hits", hits),
        ("precision", hits / k),
        ("recall", hits / target.sum()),
        ("low", target.sum()),
    ):
        np.testing.assert_allclose(value, float(row[field]), atol=1e-12)


def main():
    for f in ("plan", "train", "cal", "rank", "truth", "eval"):
        verify(U / (f + ".done"))
    dates = [
        read(U / (f + ".done"))["unix"]
        for f in ("plan", "train", "cal", "rank", "truth", "eval")
    ]
    check(
        dates == sorted(dates) and dates[3] < read(U / "truth.done")["started"],
        "execution order",
    )
    for role, script in (
        ("features/val", "medium_predict"),
        ("features/gp", "medium_predict"),
        ("train", "medium_rank"),
        ("cal", "medium_rank"),
        ("eval", "medium_eval"),
    ):
        check(
            sha(Path(__file__).with_name(script + ".py"))
            == read(U / (role + ".done"))["code"],
            "source drift",
        )
    train, tx = inputs("gp")
    val, vx = inputs("val")
    cal = np.array([r["role"] == "cal" for r in readrows(U / "partition.csv")])
    group = [r["sha256"] for r in readrows(D / "val.csv")]
    check(
        not set(np.array(group)[cal]).intersection(np.array(group)[~cal]), "shared jpeg"
    )
    check(
        not set(group).intersection(r["sha256"] for r in readrows(D / "gp.csv")),
        "train overlap",
    )
    table = readrows(U / "by_seed.csv")
    n = 0
    recorded = []
    ttrain = recount("gp", train)
    tv = recount("val", val)
    batch = []
    for m in MODELS:
        with np.load(U / "truth.npz") as truth:
            np.testing.assert_array_equal(val, truth["ids"])
            np.testing.assert_array_equal(tv[m], truth[m])
        b = tv[m].reshape(-1, 16, 3).sum(1)
        ratios = [
            int(tp) / (int(tp) + fp + fn) if tp + fp + fn else 0.0 for tp, fp, fn in b
        ]
        summary = next(
            r
            for r in readrows(U / "detection.csv")
            if r["detector"] == m and r["gt"] == "linear"
        )
        np.testing.assert_allclose(
            np.mean(ratios), float(summary["batch16"]), atol=1e-12
        )
        batch.extend(
            dict(detector=m, batch=j + 1, tp=a, fp=c, fn=d, iou=v)
            for j, ((a, c, d), v) in enumerate(zip(b, ratios))
        )
        for kind, source, x, t, ix in [
            ("train", train, tx[m], ttrain[m], np.arange(len(val))),
            ("cal", val[cal], vx[m][cal], tv[m][cal], np.flatnonzero(~cal)),
        ]:
            y = overlap(t)
            with np.load(U / f"{kind}_{m}_scores.npz") as scores:
                raw = dict(scores)
            np.testing.assert_array_equal(raw["ids"], val[ix])
            np.testing.assert_array_equal(raw["confidence"], vx[m][ix, 4])
            for seed in SEEDS:
                with np.load(U / f"{kind}_{m}_{seed}.npz") as f:
                    fit = dict(f)
                idx = np.random.default_rng(seed).permutation(len(source))[:1400]
                idx = idx[np.isfinite(y[idx])]
                check(
                    str(fit["checkpoint"]) == HASHES[m]
                    and not set(source[idx]).intersection(val[ix]),
                    "fit mismatch",
                )
                np.testing.assert_array_equal(fit["ids"], source[idx])
                np.testing.assert_array_equal(fit["y"], y[idx])
                z = (
                    (x[idx][:, fit["keep"]].astype(float) - fit["mean"])
                    / fit["std"]
                    / fit["length"]
                )
                np.testing.assert_allclose(z, fit["xtrain"], atol=1e-13)
                np.testing.assert_allclose(
                    predict(fit, vx[m][ix]), raw[f"gp_{seed}"], atol=1e-12
                )
                np.testing.assert_allclose(
                    np.interp(vx[m][ix, 4], fit["isoX"], fit["isoY"]),
                    raw[f"isotonic_{seed}"],
                    atol=1e-6,
                )
                recorded.append(
                    dict(
                        detector=m,
                        fit=kind,
                        seed=seed,
                        n=len(idx),
                        mean_y=y[idx].mean(),
                        median_gt_pixels=np.median(t[idx, 0] + t[idx, 2]),
                        overlap=0,
                    )
                )
            for label in ("full", "train8k") if kind == "train" else ("cal8k",):
                pick = (
                    np.flatnonzero(~cal) if label == "train8k" else np.arange(len(ix))
                )
                for row in table:
                    if row["split"] == label and row["detector"] == m:
                        budget(
                            row,
                            val[ix][pick],
                            overlap(tv[m])[ix][pick],
                            {k: v[pick] for k, v in raw.items()},
                        )
                        n += 1
    check(n == len(table) == 96, "results missing")
    rows(U / "batches.csv", batch)
    rows(U / "fit_audit.csv", recorded)
    write(
        U / "audit.json",
        dict(
            recounted_predictions=30000,
            replayed_fits=len(recorded),
            batch_count=len(batch),
            checked_seed_rows=n,
            GP_target_and_eval_shared_ids=0,
            GP_target_and_eval_shared_hashes=0,
            checks="Pixelwise cv2 intersection/differences from decoded GT, val 625 batches per detector, refit IDs and labels, replayed scores and budgets",
        ),
    )
    paths = [U / p for p in ("fit_audit.csv", "batches.csv", "audit.json", "eval.done")]
    marker = U / "verify.done"
    if marker.exists():
        verify(marker)
    else:
        seal(marker, paths, unix=time.time(), code=sha(Path(__file__)))
    print(read(U / "audit.json"))


if __name__ == "__main__":
    main()
