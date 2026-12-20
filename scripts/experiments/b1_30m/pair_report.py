"""Collect only the three pinned checkpoints. Recheck test arithmetic from frame-level counts."""

import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from archive_input import check, read, sha
from build import write_json
from pair_metrics import aggregate, balanced, background

NAMES = ("B0", "B1-4C", "B1-5C")
SPLITS = {"fixed_test": 2160, "B0_validation": 468, "road_diagnostic": 1963}


def save(dest, rows):
    with dest.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def trace(root, protocol):
    common = set()
    proto_id = sha(root / "protocol.json")
    order = np.load(root / "order.npy")
    check(
        order.shape == (10000, 8)
        and hashlib.sha256(order.tobytes()).hexdigest() == protocol["order_sha256"],
        "input sequence",
    )
    rng = np.random.default_rng(protocol["seed"])
    expected = np.concatenate([rng.permutation(protocol["frames"]) for _ in range(4)])[
        :80000
    ]
    check(np.array_equal(order.ravel(), expected), "B0 schedule")
    records = {}
    for name in NAMES[1:]:
        folder = root / name
        stamp = read(folder / "complete.json")
        check(
            stamp["sha256"] == sha(folder / "checkpoint.pt")
            and stamp["protocol"] == proto_id
            and stamp["name"] == name,
            name,
        )
        check(
            stamp["step"] == protocol["steps"] == 10000 and stamp["seen"] == order.size,
            "training length",
        )
        with (folder / "steps.jsonl").open() as f:
            log = list(map(json.loads, f))
        check(
            log[-1]["step"] == 10000
            and log[-1]["lr"] == 0
            and all(np.isfinite(r["loss"]) for r in log),
            "optimizer record",
        )
        check(
            [r["step"] for r in log if r["step"] % 100 == 0]
            == list(range(100, 10001, 100)),
            "training log",
        )
        common.add(stamp["shared_initial_state"])
        records[name] = {**stamp, "peak_bytes": max(r["peak_bytes"] for r in log)}
    check(len(common) == 1, "shared initialization")
    return records


def verify(root, work):
    work.mkdir(exist_ok=True, parents=True)
    protocol = read(root / "protocol.json")
    records = trace(root, protocol)
    digest = {"B0": protocol["b0"], **{k: r["sha256"] for k, r in records.items()}}
    summary = []
    supports = []
    backgrounds = []
    scores = {}
    for role, size in SPLITS.items():
        scores[role] = {}
        matching = []
        denominators = defaultdict(set)
        for name in NAMES:
            folder = root / "scores" / name / role
            s = read(folder / "summary.json")
            check(
                s["name"] == name
                and s["checkpoint"] == digest[name]
                and s["frames"] == size,
                role,
            )
            check(
                s["frames_sha256"] == sha(folder / "frames.csv"), "frame file changed"
            )
            with (folder / "frames.csv").open() as f:
                rows = [
                    {
                        k: v if k in ("id", "road", "weather") else int(v)
                        for k, v in r.items()
                    }
                    for r in csv.DictReader(f)
                ]
            ids = [r["id"] for r in rows]
            check(
                len(set(ids)) == len(rows) == size
                and (not matching or matching == ids),
                "comparison ID mismatch",
            )
            matching = ids
            for h in ("lane", "drive", "stop", "symbol"):
                if h not in s:
                    continue
                check(s[h] == aggregate(rows, h), "head aggregation")
                denominators[h].add(s[h]["tp"] + s[h]["fn"])
                supports.append(dict(role=role, model=name, head=h, **s[h]))
            if role != "road_diagnostic":
                check(
                    s["data"] == protocol["data"]
                    and background(rows) == s["background"],
                    "GT or diagnostic drift",
                )
                for zone, stats in s["background"].items():
                    denominators[zone].add(stats["known_background"])
                    backgrounds.append(dict(role=role, model=name, zone=zone, **stats))
            if role == "fixed_test":
                b, cells = balanced(rows)
                check(b == s["lane_balanced"], "environment results")
                summary.append(
                    dict(
                        model=name,
                        mean18=b["mean18"],
                        worst4=b["worst4"],
                        **b["daypart"],
                        mean432=b["mean432"],
                        lane_pooled=s["lane"]["iou"],
                        drive_pooled=s["drive"]["iou"],
                        stop_fp_frames=s["stop"]["false_alarm_frames"],
                        symbol_pooled=s.get("symbol", {}).get("iou"),
                        sha256=digest[name],
                    )
                )
            scores[role][name] = s
        check(
            all(len(a) == 1 for a in denominators.values()),
            "inconsistent label support",
        )
    env = {
        k: s["lane_balanced"]["environment"] for k, s in scores["fixed_test"].items()
    }
    groups = []
    for key in sorted(env["B0"]):
        w, ph = key.split("_")
        values = {k: env[k][key] for k in NAMES}
        groups.append(
            dict(
                weather=w,
                daypart=ph,
                **values,
                delta4_vs_B0_pp=100 * (values["B1-4C"] - values["B0"]),
                delta5_vs_B0_pp=100 * (values["B1-5C"] - values["B0"]),
                delta5_vs_4_pp=100 * (values["B1-5C"] - values["B1-4C"]),
            )
        )
    save(work / "comparison.csv", summary)
    save(work / "environments.csv", groups)
    save(work / "class_counts.csv", supports)
    save(work / "background.csv", backgrounds)
    write_json(
        work / "comparison.json",
        dict(
            protocol=protocol,
            protocol_sha256=sha(root / "protocol.json"),
            training=records,
            scores=scores,
        ),
    )
    print("Verified paired schedules, head supports and frame-level membership")
    for r in summary:
        print(r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    verify(args.root, args.work)
