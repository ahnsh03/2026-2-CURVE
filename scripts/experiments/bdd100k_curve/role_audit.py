"""Independent recomputation from frozen masks, ledger denominators and ranks."""

import sys
import time

import numpy as np
from bddio import D, R, check, read, readrows, sha, verify, write
from role_plan import NEW, TESTS, H, panel
from role_rank import DRAWS, encode
from stage_plan import PANEL, STEPS, T, sample


def close(actual, expected):
    np.testing.assert_allclose(float(actual), float(expected), atol=1e-10, rtol=1e-10)


def pixel_check(root, split, cols, truth, ledger):
    # Repeat all counts using unpacked boolean masks and no lookup tables.
    with np.load(truth) as z:
        y = z["lane"]
        ids = z["ids"]
    ix = 0
    marker = verify(root / "features" / f"{split}.done")
    for f in marker["sha256"]:
        with np.load(R / f) as part:
            end = ix + len(part["ids"])
            np.testing.assert_array_equal(ids[ix:end], part["ids"])
            for key, suffix in cols:
                p = part[key]
                for i in range(0, len(p), 32):
                    j = min(i + 32, len(p))
                    s = slice(ix + i, ix + j)
                    a = np.unpackbits(p[i:j], axis=1).view(bool)
                    b = np.unpackbits(y[s], axis=1).view(bool)
                    for k, m in (("tp", a & b), ("fp", a & ~b), ("fn", ~a & b)):
                        actual = np.count_nonzero(m, axis=1)
                        np.testing.assert_array_equal(
                            actual, [int(r[k + suffix]) for r in ledger[s]]
                        )
            ix = end
    check(ix == len(ids) == len(ledger) == 10000, "mask coverage")
    np.testing.assert_array_equal(ids, [r["id"] for r in ledger])


def check_intervals(root, stage):
    files = ["comparison"] if stage else ["comparison", "high_confidence"]
    values = {}
    for f in files:
        for r in readrows(root / (f + ".csv")):
            scope = r["scope"] if stage else ("all" if f == "comparison" else "high")
            values[(r["step"] if stage else r["split"], scope, r["method"])] = r
    pairs = readrows(root / "intervals.csv")
    for r in pairs:
        key = (r["step"] if stage else r["split"], r["scope"])
        column = "precision" if r["metric"] == "precision_pp" else "mae"
        a, b = [float(values[(*key, r[k])][column]) for k in ["method", "reference"]]
        close(r["estimate"], (a - b) * (100 if column == "precision" else 1))
        check(float(r["lower"]) <= float(r["upper"]) and int(r["draws"]) == 2000, "CI")
    return len(pairs)


def verify_lists(rows_, ranks, score, high, t, scope):
    low = t < 0.25
    if scope == "high":
        high_ids = np.flatnonzero(high)
        ix = high_ids[np.argsort(ranks[high_ids])[: len(high_ids) // 5]]
    else:
        ix = np.flatnonzero(ranks <= len(t) // 5)
    close(rows_["budget"], len(ix))
    close(rows_["hits"], low[ix].sum())
    close(rows_["precision"], low[ix].mean())
    close(
        rows_["recall"],
        low[ix].sum() / low[high if scope == "high" else slice(None)].sum(),
    )
    if score is not None:
        m = high if scope == "high" else slice(None)
        close(rows_["mae"], np.nanmean(np.abs(t[m] - score[m])))


def check_primary():
    for stage in ("plan", "fits", "rank", "truth", "evaluated", "intervals"):
        verify(H / f"{stage}.done")
    check(
        read(H / "rank.done")["unix"] < read(H / "truth.done")["opened"], "label order"
    )
    expected, _ = panel()
    all_records = readrows(H / f"{NEW}.csv")
    for key in ("id", "sha256"):
        np.testing.assert_array_equal(
            [v[key] for v in expected], [v[key] for v in all_records]
        )
    values = {
        (r["split"], r["method"], int(r["seed"])): r
        for r in readrows(H / "comparison_seeds.csv")
    }
    hi = {
        (r["split"], r["method"], int(r["seed"])): r
        for r in readrows(H / "high_confidence_seeds.csv")
    }
    for split in TESTS:
        led = readrows(H / f"{split}_ledger.csv")
        path = D / "val_labels.npz" if split == "val" else H / "truth.npz"
        pixel_check(H, split, [("masks", "")], path, led)
        target = np.array([float(r["iou"]) for r in led])
        tp, fp, fn = [np.array([int(r[k]) for r in led]) for k in ("tp", "fp", "fn")]
        np.testing.assert_array_equal(
            target,
            np.divide(
                tp, tp + fp + fn, out=np.full(len(tp), np.nan), where=tp + fp + fn != 0
            ),
        )
        np.testing.assert_array_equal(target < 0.25, [r["low"] == "True" for r in led])
        high = np.array([r["high"] == "True" for r in led])
        check(high.sum() == 2500, "incorrect high group")
        for m, s in DRAWS:
            key = encode(m, s)
            ranks = np.array([int(r["rank_" + key]) for r in led])
            score = np.array([float(r[key]) for r in led]) if s else None
            np.testing.assert_array_equal(np.sort(ranks), np.arange(1, len(led) + 1))
            verify_lists(values[split, m, s], ranks, score, high, target, "all")
            verify_lists(hi[split, m, s], ranks, score, high, target, "high")
        close(values[split, "random", 0]["precision"], np.mean(target < 0.25))
        for field in ("timeofday", "weather", "scene", "confidence", "predicted_lane"):
            for m in ("random", "confidence", "global11", "group44"):
                group = [
                    r
                    for r in readrows(H / "environments.csv")
                    if r["split"] == split and r["field"] == field and r["method"] == m
                ]
                close(sum(float(r["n"]) for r in group), len(led))
                close(sum(float(r["selected"]) for r in group), 2000)
                close(
                    sum(float(r["hits"]) for r in group),
                    np.mean(
                        [
                            float(t["hits"])
                            for (p, method, s), t in values.items()
                            if p == split and method == m
                        ]
                    ),
                )
        print("verified", split, len(led), len(DRAWS), flush=True)
    return dict(masks=20000, lists=len(DRAWS) * 2, contrasts=check_intervals(H, False))


def check_stage():
    for stage in ("plan", "rank", "evaluated"):
        verify(T / f"{stage}.done")
    check(
        read(T / "rank.done")["unix"] < read(T / "evaluated.done")["opened"],
        "GT timing",
    )
    a, _ = sample()
    led = readrows(T / "ledger.csv")
    # This ledger preserves the array name ids. CSV manifests use id.
    for row in led:
        row["id"] = row.pop("ids")
    np.testing.assert_array_equal([v["id"] for v in a], [v["id"] for v in led])
    pixel_check(T, PANEL, [(f"p{s}", str(s)) for s in STEPS], T / "truth.npz", led)
    records = readrows(T / "comparison_seeds.csv")
    total = 0
    for step in STEPS:
        tp, fp, fn = [
            np.array([int(r[k + str(step)]) for r in led]) for k in ("tp", "fp", "fn")
        ]
        target = np.divide(
            tp, tp + fp + fn, out=np.full(len(tp), np.nan), where=tp + fp + fn != 0
        )
        np.testing.assert_array_equal(
            target, np.array([float(r[f"iou{step}"]) for r in led])
        )
        high = np.array([r[f"high_{step}"] == "True" for r in led])
        check(high.sum() == 2500, "bad high count")
        for row in records:
            if int(row["step"]) != step or row["method"] == "random":
                continue
            key = str(step) + "_" + encode(row["method"], int(row["seed"]))
            ranks = np.array([int(r["rank_" + key]) for r in led])
            score = np.array([float(r[key]) for r in led]) if int(row["seed"]) else None
            verify_lists(row, ranks, score, high, target, row["scope"])
            total += row["scope"] == "all"
        print("verified", step, len(led), flush=True)
    return dict(masks=30000, lists=total, contrasts=check_intervals(T, True))


if __name__ == "__main__":
    repeat = "--stage" in sys.argv
    root = T if repeat else H
    results = check_stage() if repeat else check_primary()
    check(
        (root / "replay.log").read_text().count("ranked" if repeat else "replayed")
        == (3 if repeat else 2),
        "replay evidence",
    )
    write(
        root / "audit.json",
        dict(
            **results,
            verified_unix=time.time(),
            ledger=sha(root / "evaluated.done"),
            replay=sha(root / "replay.log"),
        ),
    )
