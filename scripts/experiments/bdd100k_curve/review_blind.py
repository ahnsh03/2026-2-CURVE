"""Exchange only a calibration matrix and a blind query with a separate reference GPR."""

import io
import os
import struct
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from bddio import R, check, digest, readrows, rows, seal, sha, verify, write, read
from review_blocks import rotation_data, slices, REPEAT, FOLDS, DETECTORS
from review_compact import DEST, panels
from review_modalities import OUT
from review_plan import SEEDS
from review_spatial import L
from review_inputs import load
from source_rank import DRAWS

TARGET = R / "30_blind"
WORKER = Path(__file__).with_name("standalone_gp.py")
RULES = ("iou_gp7", "gp7_low", "gp7_spatial", "gp7_low_mass90")
COLS = [3, 4, 11, 12, 13, 14, 17]


def ask(child, x, y, proxy, query, ids):
    packet = io.BytesIO()
    np.savez(packet, x=x[:, COLS], y=y, proxy=proxy, query=query[:, COLS], ids=ids)
    data = packet.getvalue()
    child.stdin.write(struct.pack("<Q", len(data)) + data)
    child.stdin.flush()
    n = len(ids)
    mu = np.frombuffer(child.stdout.read(n * 8), dtype="<f8")
    selected = np.frombuffer(child.stdout.read((n // 5) * 4 * 4), dtype="<i4").reshape(
        4, n // 5
    )
    check(mu.size == n and np.isfinite(mu).all(), "invalid predictions")
    for ix in selected:
        check(
            len(np.unique(ix)) == n // 5 and min(ix) >= 0 and max(ix) < n,
            "invalid order",
        )
    return mu, selected


def evaluate(child, case, seed, pick, train, test, x, y, sp, q, obs, ref):
    check(not set(train[pick]) & set(test), "overlap")
    mu, picked = ask(child, x[pick], y[pick], sp[pick], q, test)
    # Only the supervising process joins the outputs with held-out truth here.
    loss = np.nanmean(np.abs(mu - obs["iou"]))
    if "mae" in ref:
        check(abs(loss - float(ref["mae"])) < 1e-9, "independent GPR drift")
    result = []
    for name, ix in zip(RULES, picked):
        if name not in ref:
            continue
        sig = digest(ix.astype("<i4").tobytes())
        target = obs["event"] if name == "gp7_spatial" else obs["low"]
        keep = target[ix].mean()
        original, precision = ref[name]
        result.append(
            dict(
                case=case,
                seed=seed,
                policy=name,
                selected=len(ix),
                ordered_sha=sig,
                exact_order=int(sig == original),
                precision=keep,
                precision_delta=keep - float(precision),
                mae=loss,
                mae_delta=loss - float(ref["mae"]),
            )
        )
    return result


def fixed(child, inputs, s):
    ref = readrows(DEST / "draws" / f"{s}.csv")
    out = []
    for case, (train, x, y, sp, ids, q, obs) in inputs.items():
        pick = np.random.default_rng(s).permutation(len(train))[:1400]
        saved = {
            r["method"]: (
                r["order_sha"],
                r["spatial_precision" if r["method"] == "gp7_spatial" else "precision"],
            )
            for r in ref
            if r["case"] == case
        }
        saved["mae"] = next(
            r["mae"] for r in ref if r["case"] == case and r["method"] == "iou_gp7"
        )
        out.extend(evaluate(child, case, s, pick, train, ids, x, y, sp, q, obs, saved))
    return out


def rotation(child, z, data, facts, i):
    ref = readrows(OUT / "rotations" / f"{i:03d}.csv")
    tr, ev = slices(z, *divmod(i, FOLDS))
    out = []
    for m in DETECTORS:
        x, y = data[m]
        proxy = facts[m + "_event"]
        obs = dict(iou=y[ev], low=y[ev] < 0.25, event=proxy[ev])
        for s in SEEDS:
            pick = tr[np.random.default_rng(s).permutation(len(tr))[:1400]]
            r = next(
                row
                for row in ref
                if row["family"] == "prediction_7"
                and row["detector"] == m
                and int(row["seed"]) == s
            )
            saved = {
                "mae": r["mae"],
                "gp7_low": (r["low_order"], r["precision"]),
                "gp7_spatial": (r["spatial_order"], r["spatial_precision"]),
            }
            out.extend(
                evaluate(
                    child,
                    m + "_rotation",
                    s,
                    pick,
                    z["ids"],
                    z["ids"][ev],
                    x,
                    y,
                    proxy,
                    x[ev],
                    obs,
                    saved,
                )
            )
    return out


def main():
    TARGET.mkdir(exist_ok=True)
    (TARGET / "records").mkdir(exist_ok=True)
    verify(DEST / "summary.done")
    verify(OUT / "summary.done")
    if (TARGET / "checked.done").exists():
        verify(TARGET / "checked.done")
        return
    import sklearn

    cfg = dict(
        worker=sha(WORKER),
        driver=sha(Path(__file__)),
        sklearn=sklearn.__version__,
        parameters="7 channels, Matérn 3/2, length 2.8 sqrt(d), observation variance .05. No optimization. Float64 standardized fit.",
        independent="Isolated Python -I. Worker reads only IPC data: 1400 fit inputs with labels, query inputs and IDs. No evaluation targets or comparison scores. This tests the implementation, not independent performance.",
    )
    if not (TARGET / "settings.json").exists():
        write(TARGET / "settings.json", cfg)
    check(read(TARGET / "settings.json") == cfg, "changed audit")
    inputs = panels()
    z, data = rotation_data()
    facts = load(L / "val.npz")
    np.testing.assert_array_equal(z["ids"], facts["ids"])
    paths = []
    start = time.time()
    empty = TARGET / "worker"
    empty.mkdir(exist_ok=True)
    check(not any(empty.iterdir()), "worker directory is not empty")
    env = dict(
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OMP_NUM_THREADS="2",
        LANG="C.UTF-8",
    )
    with subprocess.Popen(
        [sys.executable, "-I", str(WORKER.resolve())],
        cwd=empty,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as child:
        for i in range(len(DRAWS) + FOLDS * REPEAT):
            dst = TARGET / "records" / f"{i:03d}.csv"
            marker = dst.with_suffix(".done")
            paths.append(marker)
            if marker.exists():
                verify(marker)
                continue
            if time.time() > float(os.getenv("BDD_BLIND_EXIT", "inf")):
                break
            if i < len(DRAWS):
                values = fixed(child, inputs, DRAWS[i])
            else:
                values = rotation(child, z, data, facts, i - len(DRAWS))
            rows(dst, values)
            seal(marker, [dst, TARGET / "settings.json"], unix=time.time())
            print(
                i + 1,
                round(time.time() - start, 1),
                sum(1 - r["exact_order"] for r in values),
                time.strftime("%H:%M:%S"),
                flush=True,
            )
        child.stdin.close()
        check(child.wait() == 0, "independent worker failed")
    if len(paths) == len(DRAWS) + FOLDS * REPEAT and all(f.exists() for f in paths):
        records = [
            row for marker in paths for row in readrows(marker.with_suffix(".csv"))
        ]
        details = dict(
            sets=len(paths),
            gpr_models=3
            * (len(DRAWS) * len(inputs) + FOLDS * REPEAT * len(DETECTORS) * len(SEEDS)),
            rankings=len(records),
            exact_order=sum(int(r["exact_order"]) for r in records),
            max_abs_precision_delta=max(
                abs(float(r["precision_delta"])) for r in records
            ),
            max_abs_mae_delta=max(abs(float(r["mae_delta"])) for r in records),
        )
        rows(
            TARGET / "order_diff.csv", [r for r in records if r["exact_order"] == "0"]
        ) if details["rankings"] != details["exact_order"] else None
        write(TARGET / "summary.json", details)
        seal(
            TARGET / "checked.done", [TARGET / "summary.json", *paths], unix=time.time()
        )
        print(details, flush=True)


if __name__ == "__main__":
    main()
