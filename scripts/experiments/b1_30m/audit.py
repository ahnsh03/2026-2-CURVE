"""Audit every persisted B1 record and summarize class support separately for each camera."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import time
import zipfile

import cv2
import numpy as np

from archive_input import LOCK, ROLES, Study, check, options, read, sha
from build import CHUNK, SCHEMA, counts, manifest, write_json
from masks import GRID, NAMES, PLANES, control, decode, grid_from_bytes, letterbox

PROFILE = Path(__file__).resolve().parents[3] / "config/roi9_front_v1"
ROI = cv2.imread(str(PROFILE / "regions.png"), 0)[::2, ::2].copy()
SPEC = read(PROFILE / "profile.json")
ROI_AREA = np.bincount(ROI.ravel())
check(sha(PROFILE / "regions.png") == SPEC["regions_sha256"], "ROI masks")


def verify_frame(item):
    m, train_png, eval_png, grid_bytes = item
    train, ev = decode(train_png), decode(eval_png)
    grid = grid_from_bytes(grid_bytes)
    label, valid, eval_grid, drive, drive_valid, visible = grid
    note = m["id"]
    check(np.array_equal(train.shape, ev.shape) and counts(train) == m["train"], note)
    check(
        not np.any((ev != 0) & (ev != 255))
        and int(np.count_nonzero(ev)) == m["eval_pixels"],
        note,
    )
    check(
        not np.any((train == 255) & (ev > 0))
        and not np.any((train >= 1) & (train <= 4) & (ev == 0)),
        note,
    )
    check(m["train"][0] == m["raw"][0] and m["raw"][5] == 0, ("source support", note))
    check(sum(m["raw"][1:5]) - sum(m["train"][1:5]) == m["train"][5], note)
    expected = letterbox(train, 255)
    check(
        np.array_equal(valid, expected != 255)
        and np.array_equal(eval_grid, letterbox(ev) > 0),
        note,
    )
    check(
        np.array_equal(label, np.where(valid, expected, 0))
        and counts(expected) == m["grid"],
        note,
    )
    check(
        not np.any(grid[1:] > 1)
        and np.all(visible <= eval_grid)
        and np.all(eval_grid <= valid),
        note,
    )
    check(np.array_equal(control(label), np.where(label < 4, label, 0)), note)
    check(np.array_equal(grid[1:], grid_from_bytes(grid_bytes, 4)[1:]), note)
    roi = np.zeros((2, 9), dtype=np.int64)
    if m["view"] == "front" and m["role"] == "B0":
        roi = np.array(
            [
                cv2.calcHist([ROI], [0], np.ascontiguousarray(x[12:372]), [9], [0, 9])
                .ravel()
                .astype(np.int64)
                for x in (valid, eval_grid)
            ]
        )
    return m, roi


def verify_shard(location, rows, recipe, pool):
    stamp = read(location.with_suffix(".json"))
    check(
        stamp["recipe"] == recipe and stamp["ids"] == [r["id"] for r in rows], location
    )
    check(
        sha(location) == stamp["sha256"] and location.stat().st_size == stamp["size"],
        location,
    )
    with zipfile.ZipFile(location) as z:
        data = list(map(json.loads, z.read("frames.jsonl").splitlines()))
        check(
            len(data) == len(rows) and len(z.namelist()) == 3 * len(rows) + 1, location
        )

        def inputs():
            for i, (m, r) in enumerate(zip(data, rows)):
                check(
                    all(
                        m[k] == r[k]
                        for k in (
                            "id",
                            "session",
                            "split",
                            "index",
                            "view",
                            "target_sha",
                            "rgb_sha",
                            "depth_sha",
                            "source_target",
                            "depth",
                            "pixel",
                        )
                    ),
                    r["id"],
                )
                m["role"] = r["role"]
                check(m["member"] == f"{i:03}", location)
                yield (
                    m,
                    *(
                        z.read(f"{i:03}." + s)
                        for s in ("train.png", "eval_valid.png", "grid.z")
                    ),
                )

        return list(pool.map(verify_frame, inputs())), stamp


def aggregate(records):
    fields = {}
    for col in ("raw", "train", "grid"):
        a = np.array([r[col] for r in records], dtype=np.int64)
        fields[col] = dict(pixels=a.sum(0).tolist(), frames=(a > 0).sum(0).tolist())
    return dict(
        frames=len(records),
        **fields,
        eval_pixels=sum(r["eval_pixels"] for r in records),
        grid_eval_pixels=sum(r["grid_eval_pixels"] for r in records),
        missing_depth_foreground=sum(r["missing_depth_fg"] for r in records),
        corrected=sum("junction_dash_audit" in r["source_target"] for r in records),
    )


def report(roles, roi, work):
    data = {}
    summary = []
    for role, group in roles.items():
        data[role] = {}
        for view in ("all", "front", "left", "right"):
            rows = [r for r in group if view == "all" or r["view"] == view]
            if not rows:
                continue
            a = aggregate(rows)
            data[role][view] = a
            for i, name in enumerate((*NAMES, "ignore")):
                summary.append(
                    dict(
                        role=role,
                        view=view,
                        total_frames=len(rows),
                        label=name,
                        **{
                            key + "_" + item: a[key][item][i]
                            for key in ("raw", "train", "grid")
                            for item in ("frames", "pixels")
                        },
                    )
                )
    count = data["B0"]["front"]["frames"]
    check(
        count == data["B0"]["left"]["frames"] == data["B0"]["right"]["frames"] == 8667,
        "camera counts",
    )
    regions = {
        k: dict(
            training=roi[0, i] / (count * ROI_AREA[i]),
            evaluation=roi[1, i] / (count * ROI_AREA[i]),
        )
        for i, k in enumerate(SPEC["region_names"])
    }
    with (work / "support.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    return dict(classes=[*NAMES, "ignore"], roles=data, front_roi=regions)


def main():
    parser = options()
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args()
    root = args.destination
    proto = read(root / "protocol.json")
    recipe = sha(root / "protocol.json")
    check(
        proto["schema"] == SCHEMA
        and proto["lock"] == LOCK
        and tuple(proto["planes"]) == PLANES
        and tuple(proto["grid"]) == GRID,
        "schema",
    )
    for name, expected in proto["files"].items():
        check(sha(Path(__file__).with_name(name)) == expected, name)
    study = Study(args)
    records = defaultdict(list)
    roi = np.zeros((2, 9), dtype=np.int64)
    volumes = {}
    with ThreadPoolExecutor(args.workers) as pool:
        for role, rows in manifest(study, ROLES).items():
            for start in range(0, len(rows), CHUNK):
                path = root / role / f"{start:05}.zip"
                deadline = time.monotonic() + args.wait_seconds
                while (
                    not path.with_suffix(".json").exists()
                    and time.monotonic() < deadline
                ):
                    time.sleep(2)
                batch, stamp = verify_shard(
                    path, rows[start : start + CHUNK], recipe, pool
                )
                volumes[str(path.relative_to(root))] = stamp["sha256"]
                for m, area in batch:
                    records[role].append(m)
                    roi += area
                if start % 4096 == 0 or len(records[role]) == len(rows):
                    print(
                        time.strftime("%T"),
                        role,
                        len(records[role]),
                        len(rows),
                        flush=True,
                    )
    data = report(records, roi, args.work)
    data.update(
        protocol=recipe, shards=len(volumes), frames=sum(map(len, records.values()))
    )
    write_json(args.work / "audit.json", data)
    write_json(root / "dataset.json", dict(**data, sha256=volumes))
    print("Verified", data["frames"], "frames in", len(volumes), "shards")


if __name__ == "__main__":
    main()
