"""Validate exposure and nearest recorded position independently from the training process."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from archive_input import check, read, sha
from build import write_json


def nearest(x, y):
    # One distance per timestamp, independent of the three camera views.
    return np.concatenate(
        [
            np.sqrt(
                (
                    (x[j : j + 64, 0, None] - y[:, 0]) ** 2
                    + (x[j : j + 64, 1, None] - y[:, 1]) ** 2
                ).min(1)
            )
            for j in range(0, len(x), 64)
        ]
    )


def audit(root, work, plan):
    protocol = read(root / "protocol.json")
    check(sha(work / "train.jsonl") == protocol["train"], "train IDs")
    rows = list(map(json.loads, (work / "train.jsonl").open()))
    counts = np.load(root / "class_pixels.npy")
    order = np.load(root / "order.npy")
    check(
        counts.shape == (len(rows), 5)
        and order.shape == (10000, 8)
        and hashlib.sha256(order.tobytes()).hexdigest() == protocol["order_sha256"],
        "training stream",
    )
    check((np.diff(np.sort(order, axis=1), axis=1) > 0).all(), "duplicate batch member")
    times = np.bincount(order.ravel(), minlength=len(rows))
    check(times.min() >= 3, "coverage")
    cells = np.array([f"{r['weather']}-{r['hour']:02d}" for r in rows])
    check(
        (np.sort(cells[order[:, :6]], axis=1) == sorted(protocol["cells"])).all(),
        "batch cells",
    )
    check(
        (counts[order[:, 6], 3] >= 100).all() and (counts[order[:, 7], 4] >= 100).all(),
        "support",
    )
    views = np.array([r["view"] for r in rows])
    summary = []
    for select in (cells, views):
        for k in np.unique(select):
            ix = select == k
            a = counts[ix]
            summary.append(
                dict(
                    group=str(k),
                    images=int(ix.sum()),
                    presentations=int(times[ix].sum()),
                    sessions=len({r["session"] for r, hit in zip(rows, ix) if hit}),
                    **dict(
                        zip(
                            ("white100", "yellow100", "stop100", "symbol100"),
                            (a[:, 1:] >= 100).sum(0).tolist(),
                        )
                    ),
                )
            )
    for k, d in protocol["cells"].items():
        a = counts[cells == k]
        check(
            d["frames"] == len(a)
            and d["pixels"] == a.sum(0).tolist()
            and d["support100"] == (a >= 100).sum(0).tolist()
            and d["seen"] == int(times[cells == k].sum()),
            k,
        )
    with (work / "exposure.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    positions = {}
    for f in ("frame_membership.csv.gz", "gp_reserve.csv.gz"):
        with gzip.open(plan / f, "rt") as stream:
            for r in csv.DictReader(stream):
                if r["view"] == "front":
                    positions.setdefault(r["role"], {})[r["id"]] = (
                        float(r["x"]),
                        float(r["y"]),
                    )
    train = {
        r["id"]: positions["B0"][r["id"]]
        if r["source"] == "B0"
        else (float(r["x"]), float(r["y"]))
        for r in rows
        if r["view"] == "front"
    }
    check(len(train) == 6666, "synchronized views")
    p = np.asarray(list(train.values()))
    distance = {}
    for role in ("fixed_test", "B0_validation", "GP_fit", "GP_cal", "R1"):
        d = nearest(p, np.array(list(positions[role].values())))
        distance[role] = {
            "reference": len(positions[role]),
            "within30": int((d <= 30).sum()),
            "minimum": float(d.min()),
            "median": float(np.median(d)),
            "maximum": float(d.max()),
            "prior_within30": int((d[:2335] <= 30).sum()),
            "extension_within30": int((d[2335:] <= 30).sum()),
        }
    check(distance["fixed_test"]["within30"] == 0, "test proximity")
    sampled = counts[order.ravel()]
    result = {
        "split": read(work / "split.json"),
        "manifest": sha(work / "train.jsonl"),
        "protocol": sha(root / "protocol.json"),
        "images": len(rows),
        "presentations": order.size,
        "min_views": int(times.min()),
        "max_views": int(times.max()),
        "names": ["background", "white_lane", "yellow_lane", "stopline", "road_sign"],
        "pixels": counts.sum(0).tolist(),
        "weighted_pixels": sampled.sum(0).tolist(),
        "frames100": (counts >= 100).sum(0).tolist(),
        "batches100": (counts[order].max(1) >= 100).sum(0).tolist(),
        "distances": distance,
    }
    write_json(work / "training_audit.json", result)
    print(distance)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "work", "plan"):
        p.add_argument(key, type=Path)
    audit(**vars(p.parse_args()))
