"""Independent label and rank checks. No score-dependent changes to a model or cohort."""

import numpy as np
from bddio import (
    BUDGETS,
    SEED,
    SEEDS,
    SIZES,
    A,
    C,
    D,
    G,
    M,
    S,
    check,
    read,
    readrows,
    roi,
    verify,
    write,
)
from evaluate import get_scores
from metrics import load

from quality_estimation.spatial_gp import SpatialQualityGP


def check_splits():
    names = ["qa", "train", "dev", "gp", "val"]
    sets = [readrows(D / f"{n}.csv") for n in names]
    joined = sum(sets, [])
    check(len({a["id"] for a in joined}) == len(joined), "id overlap")
    seen = set()
    for subset in sets:
        hashes = {row["sha256"] for row in subset}
        check(not seen.intersection(hashes), "cross-role byte duplicate")
        seen.update(hashes)
    check([len(v) for v in sets[:4]] == [32, 20000, 2000, 5000], "split sizes")
    with np.load(M / "order.npz") as obj:
        hist = np.bincount(obj["ix"].ravel(), minlength=20000)
        check(
            np.all(hist == 6) and obj["ids"].tolist() == [x["id"] for x in sets[1]],
            "wrong exposure",
        )
    return {k: len(v) for k, v in zip(names, sets)}


def verify_gp():
    ids = np.array([r["id"] for r in readrows(D / "gp.csv")])
    xx = load("val", ("x",))["x"]
    z, orders = get_scores("bdd")
    aliases = read(C / "experiment.json")["features"]
    for seed in SEEDS:
        ix = np.random.default_rng(seed).permutation(len(ids))
        for n in SIZES:
            k = f"gp{n}_s{seed}"
            gp = SpatialQualityGP.load(G / (k + ".npz"))
            check(gp.feature_names_.tolist() == aliases, "GP column drift")
            check(
                str(gp.checkpoint_sha256_) == read(C / "trained.done")["model_sha"],
                "GP ckpt drift",
            )
            check(
                ids[ix[:n]].tolist() == read(G / (k + ".json"))["sampled_ids"],
                "non-nested GP sets",
            )
            mu = gp.predict_mean(xx).ravel().clip(0, 1)
            np.testing.assert_allclose(mu, z[k], atol=1e-9, rtol=1e-9)
            check(
                np.array_equal(np.lexsort((z["ids"], mu)), orders[k]),
                "saved GP ranking",
            )
    return True


def independently_verify(group):
    verify(C / (group + "_evaluated.done"))
    z, orders = get_scores(group)
    ledger = readrows(A / (group + "_ledger.csv"))
    ids = np.array([v["id"] for v in ledger])
    check(np.array_equal(z["ids"], ids), "ledger row order")
    n = len(ledger)
    im = load("val" if group == "bdd" else "transfer", ("masks",))
    pred = im["masks"]
    with np.load(D / "val_labels.npz") as t:
        gt = t["lane"]
        check(np.array_equal(t["ids"], ids), "different truth")

    def col(name):
        return np.array([float(t[name]) for t in ledger])

    def bitcounts(a, b, op):
        bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
            1, dtype=np.uint8
        )
        return np.concatenate(
            [
                bits[op(a[i : i + 256], b[i : i + 256])].sum(axis=1, dtype=np.int64)
                for i in range(0, n, 256)
            ]
        )

    tp = bitcounts(pred, gt, np.bitwise_and)
    u = bitcounts(pred, gt, np.bitwise_or)
    check(
        np.array_equal(tp, col("tp")) and np.array_equal(u, tp + col("fp") + col("fn")),
        "pixel counts",
    )
    iou = np.divide(tp, u, out=np.full(n, np.nan), where=u != 0)
    np.testing.assert_allclose(iou, col("iou"), equal_nan=True)
    e = (
        ((col("near_gt") >= 200) & (col("near_gt_hit") < 0.8 * col("near_gt")))
        | ((col("near_pred") >= 50) & (col("near_pred_hit") < 0.8 * col("near_pred")))
        | ((col("off_pred") >= 100) & (col("off_pred_hit") < 0.8 * col("off_pred")))
    )
    check(np.array_equal(e, [v["event"] == "True" for v in ledger]), "event rule")
    # Reconstruct the matching mask by explicit neighbor shifts on a fixed subset.
    region = roi()
    sel = np.random.default_rng(SEED).choice(n, min(n, 128), replace=False)
    for i in sel:
        a, b = [np.unpackbits(x[i]).reshape(360, 640).astype(bool) for x in (pred, gt)]

        def hits(src, other, scope):
            y, x = np.nonzero(src & scope)
            pad = np.pad(other, 1)
            return np.logical_or.reduce(
                [pad[y + j, x + k] for j in range(3) for k in range(3)]
            ).sum()

        near = (region == 6) | (region == 7)
        other = (region <= 3) | (region == 8)
        check(
            hits(a, b, near) == int(ledger[i]["near_pred_hit"])
            and hits(b, a, near) == int(ledger[i]["near_gt_hit"])
            and hits(a, b, other) == int(ledger[i]["off_pred_hit"]),
            "tolerance matching",
        )
    for key, idx in orders.items():
        table = readrows(S / (group + "_" + key + ".csv"))
        check([r["id"] for r in table] == ids[idx].tolist(), "selection order")
        check(len(idx) == len(set(idx)) == n, "duplicate ranks")
        for b in BUDGETS:
            check(
                [r["id"] for r in table if r["selected_" + str(b)] == "1"]
                == ids[idx[: n * b // 100]].tolist(),
                "different budgets",
            )
    table = readrows(A / (group + "_methods.csv"))
    for row in table:
        k = int(row["budget"]) * n // 100
        xs = orders[row["method"]][:k]
        h = e[xs].sum()
        for key, v in dict(
            k=k,
            n=n,
            hits=h,
            errors=e.sum(),
            low_hits=(iou[xs] < 0.25).sum(),
            precision=h / k,
            recall=h / e.sum(),
            lift=(h / k) / e.mean(),
        ).items():
            check(np.isclose(float(row[key]), v), f"{key} for {row['method']}")
    summary = read(A / (group + "_summary.json"))
    check(np.isclose(np.nanmean(abs(iou - col("estimate"))), summary["mae"]), "MAE")
    check(np.isclose(np.nanmean(iou), summary["mean_iou"]), "IoU")
    for cat in ["weather", "timeofday", "scene"]:
        allrows = [
            q
            for q in readrows(A / (group + "_environment.csv"))
            if q["group"].startswith(cat + "/") and q["method"] == "Entropy"
        ]
        check(
            sum(int(t["n"]) for t in allrows) == n
            and sum(int(t["selected"]) for t in allrows) == n // 5,
            "missing environment",
        )
    return dict(
        n=n,
        images_with_recomputed_tolerance=len(sel),
        tables_verified=len(table),
        checked_pixels=int(n * 640 * 360),
        distinct_images=len(set(ids)),
    )


def main():
    paths = ["prepare", "trained", "val", "labels", "bdd_sealed", "bdd_evaluated"]
    if (C / "transfer_evaluated.done").exists():
        paths += ["transfer", "transfer_sealed", "transfer_evaluated"]
    for p in paths:
        verify(C / (p + ".done"))
    check(
        read(C / "bdd_sealed.done")["sealed_unix"]
        < (D / "val_labels.npz").stat().st_mtime,
        "ranking chronology",
    )
    check(
        read(C / "trained.done")["model_sha"] == read(C / "val.done")["model_sha"],
        "perception binding",
    )
    audit = dict(
        splits=check_splits(),
        GP_predictions_18_reloaded=verify_gp(),
        bdd=independently_verify("bdd"),
    )
    if "transfer" in paths:
        audit["transfer"] = independently_verify("transfer")
    write(C / "audit_results.json", audit)
    print(audit)


if __name__ == "__main__":
    main()
