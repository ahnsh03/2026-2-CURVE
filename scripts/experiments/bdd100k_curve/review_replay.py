"""Check an isolated detector replay and a clean refit of the repeated calibration studies.

The CPU process sees a small input snapshot, without training images or saved output
rankings. The same data and implementation are used. This is a reproducibility check,
not another test split. All comparisons keep row, feature and example order fixed.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from bddio import D, R, check, read, readrows, rows, seal, sha, verify, write
from context_plan import J
from medium_plan import HASHES, U
from review_acquisition import K
from review_alarm import Z
from review_blocks import FOLDS, REPEAT, V
from review_guard import W
from review_inputs import load
from review_plan import CASES, FRESH, Q
from review_shift import X
from review_transfer import Y

B = R / "23_replay"
CPU = B / "refit"
HERE = Path(__file__).resolve().parent
SUITE = (
    ("review_blocks", V, "blocks"),
    ("review_repeat_guard", W, "repeat"),
    ("context_repeat", J, "repeat"),
    ("review_robust", V, "summary"),
    ("review_shift", X, "shift"),
    ("shift_summary", X, "summary"),
    ("review_transfer", Y, "transfer"),
    ("transfer_summary", Y, "summary"),
    ("review_alarm", Z, "alarm"),
    ("alarm_summary", Z, "summary"),
    ("review_acquisition", K, "summary"),
)


def gpu():
    if (B / "gpu.done").exists():
        verify(B / "gpu.done")
        return
    data = []
    proof = []
    for split in ("gp", "val", FRESH):
        marker = Q / "features" / (split + ".done")
        a = verify(marker)
        p = B / "gpu" / marker.name
        b = read(p)
        check(a["weights"] == b["weights"] == HASHES, "weight mismatch")
        check(b["code"] == sha(HERE / "review_extract.py"), "replay source")
        check(a["rows"] == b["rows"], "length")
        check(a["sha256"].keys() == b["sha256"].keys(), "chunk keys")
        proof.extend([marker, p])
        matched = 0
        n = 0
        for f, h in a["sha256"].items():
            dst = B / "gpu" / Path(f).name
            check(sha(dst) == b["sha256"][f], "replay digest")
            orig, copy = load(R / f), load(dst)
            check(orig.keys() == copy.keys(), "mismatched columns")
            for k, x in orig.items():
                np.testing.assert_array_equal(x, copy[k], strict=True)
            matched += int(h == b["sha256"][f])
            n += sum(len(x) for k, x in orig.items() if k.startswith("p_"))
            proof.append(dst)
        data.append(
            dict(
                split=split,
                examples=a["rows"],
                mask_feature_pairs=n,
                total_chunks=len(a["sha256"]),
                same_hash=matched,
                code_before=a["code"],
                code_now=b["code"],
                seconds_first=a["seconds"],
                seconds_replay=b["seconds"],
                gpu=b["gpu"],
            )
        )
    check(
        sum(r["mask_feature_pairs"] for r in data) == 37960, "unexpected sample count"
    )
    rows(B / "gpu.csv", data)
    seal(
        B / "gpu.done", [B / "gpu.csv", *proof], unix=time.time(), exact_arr_match=37960
    )
    print("GPU pixel masks and 24-column matrices: all 37960 pairs match", flush=True)


def inputs():
    if (B / "inputs.done").exists():
        verify(B / "inputs.done")
        return
    wanted = {
        R / "00_control" / "trained.done",
        R / "00_control" / "experiment.json",
        D / "val_meta.csv",
        J / "features" / "val.npz",
    }
    for split in ("val", "gp", FRESH):
        wanted.add((Q if split == FRESH else D) / (split + ".csv"))
        wanted.add(Q / (split + "_inputs.npz"))
    for case in CASES:
        wanted.add(Q / (case + "_truth.npz"))
    for marker in [
        Q / "verify.done",
        Q / "val_inputs.done",
        U / "truth.done",
        U / "train.done",
        W / "eval.done",
        J / "eval.done",
    ]:
        wanted.add(marker)
        for rel in verify(marker)["sha256"]:
            wanted.add(R / rel)
    copies = []
    for src in sorted(wanted):
        check(src.is_file() and src.stat().st_size < 50_000_000, "unexpected input")
        dest = CPU / src.relative_to(R)
        dest.parent.mkdir(exist_ok=True, parents=True)
        if not dest.exists():
            shutil.copyfile(src, dest)
        check(sha(src) == sha(dest), "copied inputs")
        copies.extend([src, dest])
    seal(B / "inputs.done", copies, unix=time.time())


def compare(original, replay):
    if sha(original) == sha(replay):
        return "sha256"
    if original.suffix == ".npz":
        a, b = load(original), load(replay)
        check(a.keys() == b.keys(), "different keys")
        for k in a:
            np.testing.assert_array_equal(a[k], b[k], strict=True)
        return "exact_array"
    check(original.suffix in (".csv", ".interval"), "unexpected artifact")
    a, b = readrows(original), readrows(replay)
    for x, y in zip(a, b, strict=True):
        check(x.keys() == y.keys(), "schema drift")
        for c in x:
            if x[c] != y[c]:
                check(
                    c
                    not in (
                        "selected_idx_digest",
                        "selected",
                        "fit_sha",
                        "ids_digest",
                        "seed",
                        "labels",
                        "hits",
                        "method",
                        "detector",
                    ),
                    "discrete mismatch",
                )
                np.testing.assert_allclose(
                    float(x[c]), float(y[c]), rtol=1e-11, atol=1e-12, equal_nan=True
                )
    return "numerical_tolerance"


def confirm(study, folder, marker):
    rel = folder.relative_to(R)
    src = folder / (marker + ".done")
    dst = CPU / rel / src.name
    record = B / (study + ".done")
    if record.exists():
        verify(record)
        return
    verify(src)
    # Child controls contain paths relative to their own run, including timestamps.
    # Validate each manifest at its own root; compare payload bytes across runs below.
    for child, expected in read(dst)["sha256"].items():
        nested = CPU / child
        check(nested.resolve().is_relative_to(CPU.resolve()), "invalid replay path")
        check(sha(nested) == expected, "refit hash mismatch " + child)
    evidence = [src, dst]
    results = []

    def match(p):
        d = CPU / p.relative_to(R)
        op = compare(p, d)
        evidence.extend([p, d])
        results.append(
            dict(
                path=p.relative_to(R).as_posix(),
                comparison=op,
                sha256=sha(p),
                second_sha256=sha(d),
            )
        )

    if marker != "summary" or folder == K:
        for i in range(FOLDS * REPEAT):
            p = folder / "rotations" / f"{i:03d}"
            for ext in [".csv", ".interval", ".npz"] if folder == V else [".csv"]:
                match(p.with_suffix(ext))
        if folder == V:
            match(V / "layouts.npz")
        if folder == Z:
            match(Z / "fixed.csv")
            for f in sorted(Z.glob("*.npz")):
                match(f)
    if marker == "summary":
        for p in read(src)["sha256"]:
            if p.endswith(".csv"):
                match(R / p)
    check(results, "missing outputs")
    table = B / (study + ".csv")
    rows(table, results)
    seal(
        record,
        [table, *evidence],
        verified=len(results),
        exact=sum(r["comparison"] == "sha256" for r in results),
        unix=time.time(),
    )


def replay():
    B.mkdir(exist_ok=True)
    inputs()
    if (B / "refit.done").exists():
        verify(B / "refit.done")
        return
    markers = []
    for script, folder, marker in SUITE:
        now = time.time()
        done = B / (script + ".done")
        if not done.exists():
            print("start", script, time.strftime("%H:%M:%S"), flush=True)
            with (B / (script + ".log")).open("a") as fp:
                subprocess.run(
                    [sys.executable, str(HERE / (script + ".py"))],
                    env=dict(os.environ, RUN=str(CPU), PYTHONDONTWRITEBYTECODE="1"),
                    stdout=fp,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            confirm(script, folder, marker)
        result = verify(done)
        print(
            "checked",
            script,
            result["exact"],
            result["verified"],
            round(time.time() - now, 1),
            time.strftime("%H:%M:%S"),
            flush=True,
        )
        markers.append(done)
    tables = [read(p) for p in markers]
    write(
        B / "refit.json",
        dict(
            stages=len(markers),
            verified=sum(p["verified"] for p in tables),
            same_hash=sum(p["exact"] for p in tables),
        ),
    )
    seal(
        B / "refit.done",
        [B / "refit.json", B / "inputs.done", *markers],
        unix=time.time(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["refit", "gpu"])
    task = parser.parse_args().task
    gpu() if task == "gpu" else replay()
