"""Balanced 11/13/15 training only. Reuse the B0 images by position and bake new views."""

import csv
import gzip
import hashlib
import json
import sqlite3
import time
import zipfile
import zlib
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from archive_input import check, options, read, sha, stream
from build import write_json
from masks import decode, grid_from_bytes, letterbox, targets
from side_radius import SideRecipe


def select(args):
    src = args.outputs
    ext = src / "range40_15000_session_plan_20261209/B0_optional_extension.csv.gz"
    locked = src / "range40_cumulative_15k_20261209/locked"
    subset = src / "b1_side30_20261220/recorded_11_17.jsonl"
    check(
        sha(ext) == "79f5e848c6b37b22e43ed97082eb4dc0a7971f8e764f254f9e03318231a703e8"
        and sha(subset)
        == "94b612444e90c2a95b6244b88570f074193c87f04165b6aecf599b7f1d2eb48c",
        "source split",
    )
    check(
        sha(locked / "protocol.json")
        == "6926db4663e0c5160b27faaac48581d98507bff73e156f78700c7612999e11f8",
        "split",
    )
    table = read(locked / "protocol.json")["roles"]
    orig = [json.loads(l) for l in (locked / "B0.jsonl").open()]
    check(sha(locked / "B0.jsonl") == table["B0"]["sha256"], "B0")
    out = []
    for m in map(json.loads, subset.open()):
        if m["hour"] not in (11, 13, 15):
            continue
        r = orig[m["position"]]
        check(
            m["id"] == r["id"]
            and m["rgb_sha"] == r["rgb_sha"]
            and m["time_source"] == "recorded",
            "B0 ID",
        )
        out.append(
            dict(m, session=r["session"], view=r["view"], pixel=r["pixel"], source="B0")
        )
    check(len(out) == 7005, "strict B0")
    with gzip.open(ext, "rt") as f:
        extra = list(csv.DictReader(f))
    groups = Counter((r["weather"], int(r["hour"])) for r in out)
    db = sqlite3.connect(
        (src / "lane_gt_40m_20261209/dataset.sqlite").resolve().as_uri()
        + "?mode=ro&immutable=1",
        uri=True,
    )
    records = []
    for r in extra:
        key = r["weather"], int(r["hour"])
        if groups[key] >= 3333:
            continue
        groups[key] += 1
        m = db.execute(
            "select image,rgb_sha,source_target,target_sha,source_depth,depth_sha,height,width from frames where split=? and sample_id=? and view=?",
            (r["split"], r["id"], r["view"]),
        ).fetchone()
        check(m[0] == r["image"] and m[1] == r["rgb"], "archive RGB")
        records.append(
            dict(
                r,
                hour=key[1],
                rgb_sha=m[1],
                source_target=m[2],
                target_sha=m[3],
                depth=m[4],
                depth_sha=m[5],
                height=m[6],
                width=m[7],
                source="extension",
                position=len(records),
            )
        )
    db.close()
    rows = out + records
    check(len(records) == 12993 and set(groups.values()) == {3333}, groups)
    triplets = defaultdict(list)
    for r in rows:
        check(
            r["weather"] in ("Sunny", "Foggy") and r["hour"] in (11, 13, 15),
            "outside protocol",
        )
        triplets[r["session"], r.get("frame_id", r["id"].split("/")[-1])].append(
            r["view"]
        )
    check(
        all(sorted(v) == ["front", "left", "right"] for v in triplets.values()),
        "camera sync",
    )
    keys = ("session", "rgb_sha", "pixel")
    ids = {k: {r[k] for r in rows} for k in keys}
    check(
        len(ids["pixel"]) == len(ids["rgb_sha"]) == len(rows), "duplicate training RGB"
    )
    validation = {}
    for role in list(table) + ["road_diagnostic"]:
        if role == "B0":
            continue
        if role == "road_diagnostic":
            other = list(
                csv.DictReader((src / "b1_30m_20261220/road_support.csv").open())
            )
        else:
            f = locked / (role + ".jsonl")
            check(sha(f) == table[role]["sha256"], role)
            other = list(map(json.loads, f.open()))
        hits = {k: sum(r[k] in ids[k] for r in other) for k in keys}
        validation[role] = hits
        check(not any(hits.values()), (role, hits))
    print(len(rows), groups, len(triplets), len(ids["session"]), validation, flush=True)
    manifest = args.work / "train.jsonl"
    content = "".join(json.dumps(r) + "\n" for r in rows)
    if manifest.exists():
        check(manifest.read_text() == content, "manifest changed")
    else:
        manifest.write_text(content)
    write_json(
        args.work / "split.json",
        dict(
            views=len(rows),
            sessions=len(ids["session"]),
            triplets=len(triplets),
            prior=len(out),
            added=len(records),
            overlap=validation,
            train_sha256=sha(manifest),
            per_group={str(k): v for k, v in groups.items()},
        ),
    )
    return records


def bake(args, rows):
    recipe = SideRecipe(args.outputs / "lane_gt_40m_20261209/recipe")
    palette = read(args.outputs / "lane_gt_40m_20261209/recipe/palette.json")
    policy = read(
        Path(__file__).resolve().parents[3]
        / "config/perception_target_policy_v3_actor_negative.json"
    )
    drive = [
        tuple(palette[k][::-1])
        for k in policy["targets"]["drivable"]["positive_classes"]
    ]

    def prepare(item):
        r, s, d, b = item
        rgb = cv2.cvtColor(decode(b), cv2.COLOR_BGR2RGB)
        h = hashlib.sha256(np.array(rgb.shape, dtype=np.int64).tobytes())
        h.update(rgb)
        check(h.hexdigest() == r["pixel"], "source pixels")
        sem, depth = decode(s), decode(d)
        check(
            rgb.shape[:2]
            == depth.shape
            == sem.shape[:2]
            == tuple(reversed(recipe.cameras[r["view"]]["size"])),
            "rig",
        )
        ids = recipe.semantic(sem)
        train, ev = targets(ids, recipe.inside(depth, r["view"]))
        grid = letterbox(train, 255)
        y = np.zeros((6, 384, 640), np.uint8)
        y[0] = np.where(grid == 255, 0, grid)
        y[1] = grid != 255
        y[2] = letterbox(ev.astype("u1"))
        area = np.zeros_like(depth)
        for color in drive:
            area |= cv2.inRange(sem[:, :, :3], color, color)
        y[3] = letterbox(area // 255)
        y[4] = letterbox(np.ones_like(depth))
        check(
            not np.any((y[0] > 0) & (y[2] == 0))
            and not np.any((y[1] > 0) & (y[4] == 0)),
            "mask",
        )
        x = np.full((384, 640, 3), 114, np.uint8)
        if r["view"] == "front":
            x[12:372] = cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_AREA)
        else:
            x[:, 64:576] = cv2.resize(rgb, (512, 384), interpolation=cv2.INTER_AREA)
        blob = zlib.compress(y, 1)
        check(np.array_equal(grid_from_bytes(blob), y), "pack")
        return r, x, blob

    dest = args.destination / "extension"
    dest.mkdir(exist_ok=True, parents=True)
    fingerprint = sha(args.work / "train.jsonl")
    todo = []
    for i in range(0, len(rows), 128):
        stem = dest / f"{i:05}"
        stamp = stem.with_suffix(".json")
        if stamp.exists():
            m = read(stamp)
            check(
                m["train"] == fingerprint
                and sha(stem.with_suffix(".x.npy")) == m["rgb"]
                and sha(stem.with_suffix(".zip")) == m["gt"],
                "cache drift",
            )
        else:
            todo.extend(rows[i : i + 128])
    if todo:

        def start(pool):
            queue = deque()
            for sample in stream(args, todo, rgb=True):
                queue.append(pool.submit(prepare, sample))
                if len(queue) >= 10:
                    yield queue.popleft().result()
            for j in queue:
                yield j.result()

        with ThreadPoolExecutor(5) as pool:
            jobs = start(pool)
            for off in range(0, len(todo), 128):
                chunk = todo[off : off + 128]
                stem = dest / f"{chunk[0]['position']:05}"
                rgb = stem.with_suffix(".x.npy")
                gt = stem.with_suffix(".zip")
                arr = np.lib.format.open_memmap(
                    rgb, mode="w+", shape=(len(chunk), 384, 640, 3), dtype="u1"
                )
                with zipfile.ZipFile(gt, "w") as z:
                    for j, row in enumerate(chunk):
                        r, x, blob = next(jobs)
                        check(r == row, "source order")
                        arr[j] = x
                        z.writestr(f"{j:03}.grid.z", blob)
                arr.flush()
                del arr
                write_json(
                    stem.with_suffix(".json"),
                    dict(
                        ids=[r["id"] for r in chunk],
                        train=fingerprint,
                        gt=sha(gt),
                        rgb=sha(rgb),
                    ),
                )
                if off % 1024 == 0:
                    print(time.strftime("%T"), off + len(chunk), len(todo), flush=True)
            check(next(jobs, None) is None, "surplus")
    write_json(
        dest / "complete.json",
        dict(train=fingerprint, total=len(rows), code=sha(Path(__file__))),
    )


if __name__ == "__main__":
    p = options()
    p.add_argument("--destination", type=Path, required=True)
    args = p.parse_args()
    bake(args, select(args))
