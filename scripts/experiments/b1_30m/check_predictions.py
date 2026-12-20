"""Recount every validation and test frame from the persisted class maps, using NumPy."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np

from archive_input import check, read, sha
from build import write_json
from masks import grid_from_bytes
from pair_report import NAMES


def confusion(truth, output, mask, size):
    joint = truth.astype(np.int32) * size + output
    # Extra bin catches invalid pixels and is removed before scoring.
    joint[~mask] = size * size
    return np.bincount(joint.ravel(), minlength=size * size + 1)[:-1].reshape(
        size, size
    )


def totals(matrix, ids):
    tp = matrix[np.ix_(ids, ids)].sum()
    return tuple(map(int, (tp, matrix[:, ids].sum() - tp, matrix[ids].sum() - tp)))


def run(root, labels, dest, names=NAMES):
    profile = Path(__file__).resolve().parents[3] / "config/roi9_front_v1"
    roi = cv2.imread(str(profile / "regions.png"), 0)[::2, ::2]
    region = np.pad(roi, ((12, 12), (0, 0)), constant_values=255)
    data = read(labels / "dataset.json")
    protocol = read(root / "protocol.json")
    check(
        sha(labels / "dataset.json") == protocol.get("data", protocol.get("version")),
        "dataset hash",
    )
    checked = Counter()
    matrices = {}
    artifacts = {}
    for role in ("fixed_test", "B0_validation"):
        rows = {}
        hashes = {}
        for model in names:
            path = root / "scores" / model / role
            with (path / "frames.csv").open() as f:
                rows[model] = list(csv.DictReader(f))
            hashes[model] = read(path / "summary.json")["checkpoint"]
        matrices[role] = {name: np.zeros((5, 5), dtype=np.int64) for name in names}
        for file in sorted((labels / role).glob("*.zip")):
            check(sha(file) == data["sha256"][role + "/" + file.name], "shard digest")
            first = int(file.stem)
            preds = {}
            for name in names:
                rel = Path(name) / role / (file.stem + ".npz")
                npz = root / "scores" / rel
                artifacts[str(rel)] = sha(npz)
                with np.load(npz) as bundle:
                    check(str(bundle["checkpoint"]) == hashes[name], "prediction ID")
                    preds[name] = bundle["pred"]
            with zipfile.ZipFile(file) as z:
                meta = z.read("frames.jsonl").splitlines()
                for name, p in preds.items():
                    check(
                        p.shape == (len(meta), 384, 640)
                        and p.dtype == np.uint8
                        and p.max() < 16,
                        "layout",
                    )
                    check(
                        (p & 7).max() < (5 if name in ("B1-5C", "B1-C5") else 4),
                        "class overflow",
                    )
                for i, line in enumerate(meta):
                    r = json.loads(line)
                    gt, valid, score, drive, dv, _ = grid_from_bytes(
                        z.read(r["member"] + ".grid.z")
                    )
                    bg = (valid > 0) & (gt == 0)
                    for name, p in preds.items():
                        result = rows[name][first + i]
                        check(result["id"] == r["id"], "frame ID")
                        pred = p[i] & 7
                        mat = confusion(gt, pred, score > 0, 5)
                        matrices[role][name] += mat
                        dr = confusion(drive, p[i] >> 3, dv > 0, 2)
                        terms = {
                            "lane": totals(mat, [1, 2]),
                            "stop": totals(mat, [3]),
                            "drive": totals(dr, [1]),
                        }
                        if name in ("B1-5C", "B1-C5"):
                            terms["symbol"] = totals(mat, [4])
                        for head, expected in terms.items():
                            actual = tuple(
                                int(result[head + "_" + k]) for k in ("tp", "fp", "fn")
                            )
                            check(actual == expected, (name, role, head, i))
                        false = bg & ((pred == 1) | (pred == 2))
                        hit_counts = np.bincount(region[false], minlength=256)
                        other_counts = np.bincount(
                            region[false & (score == 0)], minlength=256
                        )
                        for counts, suffix in (
                            (hit_counts, "_fp"),
                            (other_counts, "_outside_fp"),
                        ):
                            a, b = counts[:4].sum(), counts[8]
                            check(
                                [
                                    int(result[k + suffix])
                                    for k in ("upper", "hood", "combined")
                                ]
                                == [a, b, a + b],
                                "ROI check",
                            )
                        checked[name + "/" + role] += 1
        print(role, "all stored maps and TP/FP/FN counts agree", flush=True)
    check(sum(checked.values()) == 2628 * len(names), "missing predictions")
    write_json(dest, dict(verified=checked, files=artifacts))
    write_json(
        dest.with_name("confusion.json"),
        {
            role: {name: m.tolist() for name, m in by_model.items()}
            for role, by_model in matrices.items()
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "labels", "destination"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    run(args.root, args.labels, args.destination, ("B1-C5",) if args.control else NAMES)
