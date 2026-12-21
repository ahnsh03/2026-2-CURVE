"""Replay single-image output summaries through isolated source-fitted GP bundles."""

import argparse
import time
import numpy as np
from bddio import R, check, rows, save, seal, verify
from compact_plan import ROOT
from medium_plan import HASHES
from review_compact import DEST
from review_gp import infer, regress
from review_guard import floor_score, guard
from review_inputs import load
from review_modalities import GROUPS
from review_plan import Q, SEEDS
from review_spatial import L
from role_rank import order
from source_protocol import SRC
from source_rank import DETS

NAMES = ("iou", "low", "spatial")
RANKS = ("iou_gp7", "gp7_low", "gp7_low_mass90", "gp7_spatial")
BITS = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)


def group_fit():
    marker = ROOT / "models.done"
    if marker.exists():
        verify(marker)
        return
    verify(ROOT / "plan.done")
    verify(SRC / "inputs.done")
    data = load(SRC / "source.npz")
    folder = ROOT / "fits"
    folder.mkdir(exist_ok=True)
    files = []
    for m in DETS:
        for seed in SEEDS:
            select = np.random.default_rng(seed).permutation(len(data["ids"]))[:1400]
            a = data[m + "_x"][select]
            y = data[m + "_iou"][select]
            sp = data[m + "_event"][select]
            inputs = a[:, GROUPS["prediction_7"]].copy()
            cut = floor_score(a[(a[:, 11] == 0) & np.isfinite(y), 12])
            export = dict(
                ids=data["ids"][select],
                cutoff=cut,
                model_sha=HASHES[m],
                names=np.array(
                    [
                        "log_lane_area",
                        "soft_overlap",
                        "has_lane",
                        "log_mass",
                        "peak",
                        "log_ambiguous",
                        "entropy",
                    ]
                ),
            )
            for task, target in zip(
                NAMES, (y, (y < 0.25).astype(float), sp.astype(float))
            ):
                fit = regress(inputs, target, 7)
                for key, value in fit.items():
                    export[task + "__" + key] = value
            path = folder / f"{m}_{seed}.npz"
            save(path, **export)
            files.append(path)
    seal(marker, [ROOT / "plan.done", SRC / "inputs.done", *files], unix=time.time())


def predict(data, q, test):
    out = {}
    for task in NAMES:
        model = {
            k.split("__", 1)[1]: v for k, v in data.items() if k.startswith(task + "__")
        }
        out[task] = infer(model, q)
    mu = out["iou"].clip(0, 1)
    empty = q[:, 2] == 0
    kept = empty & (q[:, 3] >= float(data["cutoff"]))
    return dict(
        estimated=mu,
        iou_gp7=order(mu, test),
        gp7_low=order(-out["low"], test),
        gp7_spatial=order(-out["spatial"], test),
        gp7_low_mass90=guard(-out["low"], test, empty, kept),
    )


def rank_one(m, b):
    marker = ROOT / f"{m}_{b}_rank.done"
    if marker.exists():
        verify(marker)
        return
    src = ROOT / "features" / f"{m}_{b}.done"
    meta = verify(src)
    check(meta["weight"] == HASHES[m], "wrong model")
    verify(Q / "features" / "val.done")
    records = []
    q = []
    ids = []
    ms = []
    for key in sorted(meta["sha256"]):
        file = R / key
        offset = file.stem.split("_")[-1]
        a = load(file)
        old = load(Q / "features" / ("val_" + offset + ".npz"))
        np.testing.assert_array_equal(a["ids"], old["ids"])
        diff = BITS[a["packed"] ^ old["p_" + m]].sum(1)
        err = np.abs(a["x"] - old["x_" + m][:, GROUPS["prediction_7"]])
        for i, ident in enumerate(a["ids"]):
            records.append(
                dict(id=ident, changed_pixels=diff[i], max_delta=err[i].max())
            )
        q.append(a["x"])
        ids.append(a["ids"])
        ms.append(a["ms"])
    test = np.concatenate(ids)
    q = np.concatenate(q).astype(float)
    check(q.shape == (10000, 7), "wrong input shape")
    paths = [src, ROOT / "models.done"]
    measures = []
    for s in SEEDS:
        fit = load(ROOT / "fits" / f"{m}_{s}.npz")
        check(
            str(fit["model_sha"]) == HASHES[m] and not set(fit["ids"]) & set(test),
            "bad bundle",
        )
        ref = load(DEST / f"{m}_full_{s}.npz")
        np.testing.assert_array_equal(fit["ids"], ref["fit"])
        np.testing.assert_array_equal(test, ref["ids"])
        res = predict(fit, q, test)
        changed = abs(res["estimated"] - ref["estimated"])
        for name in RANKS:
            keep = res[name] <= 2000
            prev = ref[name] <= 2000
            check(keep.sum() == prev.sum() == 2000, "budget drift")
            measures.append(
                dict(
                    detector=m,
                    batch=b,
                    seed=s,
                    method=name,
                    common=(keep & prev).sum(),
                    mean_abs_change=changed.mean(),
                    max_abs_change=changed.max(),
                )
            )
        path = ROOT / f"{m}_{b}_{s}.npz"
        save(path, ids=test, **res)
        paths.append(path)
    prefix = f"{m}_{b}"
    times = np.concatenate(ms)[1:]
    for name, content in (("masks", records), ("orders", measures)):
        path = ROOT / (prefix + "_" + name + ".csv")
        rows(path, content)
        paths.append(path)
    seal(
        marker,
        paths,
        unix=time.time(),
        p50_batch_ms=np.median(times),
        p95_batch_ms=np.quantile(times, 0.95),
        changed_images=sum(int(r["changed_pixels"] > 0) for r in records),
        pixel_difference=sum(int(r["changed_pixels"]) for r in records),
        max_abs_feature_delta=max(float(r["max_delta"]) for r in records),
    )
    print("ranked", m, b, flush=True)


def rank_all():
    group_fit()
    markers = []
    for m in DETS:
        for b in (16, 1):
            rank_one(m, b)
            markers.append(ROOT / f"{m}_{b}_rank.done")
    if not (ROOT / "rank.done").exists():
        seal(ROOT / "rank.done", markers, unix=time.time())


def evaluate():
    verify(ROOT / "rank.done")
    if (ROOT / "eval.done").exists():
        verify(ROOT / "eval.done")
        return
    from bddio import readrows

    verify(L / "val.done")
    gt = load(L / "val.npz")
    checked = []
    for m in DETS:
        actual = gt[m + "_low"]
        error = gt[m + "_event"]
        for b in (16, 1):
            state = verify(ROOT / f"{m}_{b}_rank.done")
            measure = readrows(ROOT / f"{m}_{b}_orders.csv")
            for s in SEEDS:
                fresh = load(ROOT / f"{m}_{b}_{s}.npz")
                ref = load(DEST / f"{m}_full_{s}.npz")
                np.testing.assert_array_equal(gt["ids"], fresh["ids"])
                for method in RANKS:
                    row = next(
                        t
                        for t in measure
                        if int(t["seed"]) == s and t["method"] == method
                    )
                    x = fresh[method] <= 2000
                    baseline = ref[method] <= 2000
                    check(int(row["common"]) == (x & baseline).sum(), "list difference")
                    proxy = error if method == "gp7_spatial" else actual
                    checked.append(
                        dict(
                            **row,
                            changed_masks=state["changed_images"],
                            changed_pixels=state["pixel_difference"],
                            p50_batch_ms=state["p50_batch_ms"],
                            p95_batch_ms=state["p95_batch_ms"],
                            original_hits=(baseline & proxy).sum(),
                            replay_hits=(x & proxy).sum(),
                            target="spatial" if method == "gp7_spatial" else "low",
                            max_abs_feature_delta=state["max_abs_feature_delta"],
                        )
                    )
    rows(ROOT / "comparison.csv", checked)
    seal(
        ROOT / "eval.done",
        [ROOT / "rank.done", L / "val.done", ROOT / "comparison.csv"],
        unix=time.time(),
    )


def audit():
    from bddio import readrows

    verify(DEST / "summary.done")
    verify(ROOT / "models.done")
    verify(ROOT / "rank.done")
    verify(ROOT / "eval.done")
    table = readrows(ROOT / "comparison.csv")
    truth = load(L / "val.npz")
    total = 0
    for m in DETS:
        for b in (16, 1):
            verify(ROOT / f"{m}_{b}_rank.done")
            verify(ROOT / "features" / f"{m}_{b}.done")
            for seed in SEEDS:
                z = load(ROOT / f"{m}_{b}_{seed}.npz")
                ref = load(DEST / f"{m}_full_{seed}.npz")
                np.testing.assert_array_equal(z["ids"], truth["ids"])
                for method in RANKS:
                    matches = [
                        r
                        for r in table
                        if r["detector"] == m
                        and int(r["batch"]) == b
                        and int(r["seed"]) == seed
                        and r["method"] == method
                    ]
                    check(len(matches) == 1, "missing order")
                    row = matches[0]
                    event = truth[m + ("_event" if method == "gp7_spatial" else "_low")]
                    ix = np.argsort(z[method])[:2000]
                    prev = np.argsort(ref[method])[:2000]
                    check(
                        int(row["common"]) == len(set(ix) & set(prev))
                        and int(row["original_hits"]) == event[prev].sum()
                        and int(row["replay_hits"]) == event[ix].sum(),
                        "wrong hits",
                    )
                    total += 1
    check(total == len(table) == 48, "incomplete audit")
    print(total, "single/batch comparisons checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["fits", "rank", "score", "verify"])
    task = parser.parse_args().task
    {"fits": group_fit, "rank": rank_all, "score": evaluate, "verify": audit}[task]()
