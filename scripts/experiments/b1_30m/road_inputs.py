"""Reconstruct only the listed historical road frames. A shared session is not a frame ID."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import zipfile
import zlib

import cv2
import numpy as np
from archive_input import check, options, read, sha, stream
from build import write_json
from masks import decode, letterbox
from quality_estimation.rgb_encoding import jpeg_roundtrip_rgb

LIST_SHA = "5005a173da2b6ee2854291c762793d12bf6bb317c0e84e038aa665636c070f80"


def prepare(item):
    r, sb, db, rb = item
    rgb = cv2.cvtColor(decode(rb), cv2.COLOR_BGR2RGB)
    h = hashlib.sha256(np.asarray(rgb.shape, dtype=np.int64).tobytes())
    h.update(rgb)
    check(h.hexdigest() == r["pixel"], "raw RGB")
    image = np.full((384, 640, 3), 114, "u1")
    image[12:372] = cv2.resize(
        jpeg_roundtrip_rgb(rgb, 90), (640, 360), interpolation=cv2.INTER_AREA
    )
    depth = decode(db)
    sem = cv2.imdecode(np.frombuffer(sb, "u1"), cv2.IMREAD_COLOR)
    check(depth.shape == sem.shape[:2] == rgb.shape[:2] == (720, 1280), "geometry")
    stop = cv2.inRange(sem, (0, 0, 255), (0, 0, 255)) > 0
    valid = (depth > 0) & (depth <= 76)
    # Use the historical 3-bit layout for stop-line-only scores.
    y = letterbox(np.where(valid, np.where(stop, 7, 4), 0).astype("u1"))
    check(int(((y & 7) == 7).sum()) == int(r["grid_px"]), "grid support")
    check(int((stop & valid).sum()) == int(r["valid_px"]), "native support")
    return r, image, y, zlib.compress(image, 1), zlib.compress(y, 1)


def build(args):
    check(sha(args.list) == LIST_SHA, "historical list")
    with args.list.open() as f:
        rows = list(csv.DictReader(f))
    check(len({r["id"] for r in rows}) == len(rows) == 1963, "road frames")
    locked = args.outputs / "range40_cumulative_15k_20261209/locked"
    check(
        sha(locked / "protocol.json")
        == "6926db4663e0c5160b27faaac48581d98507bff73e156f78700c7612999e11f8",
        "prior protocol",
    )
    held = {k: {r[k] for r in rows} for k in ("session", "pixel", "rgb")}
    bank = {}
    for role, src in read(locked / "protocol.json")["roles"].items():
        path = locked / (role + ".jsonl")
        check(sha(path) == src["sha256"], role)
        with path.open() as f:
            for i, r in enumerate(map(json.loads, f)):
                if role in ("R2", "R3"):
                    if r["rgb"] in held["rgb"]:
                        bank[r["id"]] = (role, i, r)
                else:
                    check(all(r[k] not in v for k, v in held.items()), "overlap")
    out = args.destination
    out.mkdir(exist_ok=True, parents=True)
    previous = 0
    offsets = {}
    for role, i, r in bank.values():
        key = (role, i // 128)
        if key in offsets:
            continue
        stem = f"{i // 128 * 128:05}"
        x = args.runs / "range40-cumulative-15k-20261209/cache" / role / stem
        y = args.runs / "b0-40m-rd-gp-30m-15k-20261209/cache" / role / stem
        xi, yi = (read(p.with_suffix(".json")) for p in (x, y))
        check(xi["ids"] == yi["ids"] and yi["range_m"] == 30, "reference IDs")
        offsets[key] = (
            xi["ids"],
            np.load(x.with_suffix(".x.npy"), mmap_mode="r"),
            np.load(y.with_suffix(".y.npy"), mmap_mode="r"),
        )

    def pending(pool):
        tasks = deque()
        for item in stream(args, rows, rgb=True):
            tasks.append(pool.submit(prepare, item))
            if len(tasks) >= 6:
                yield tasks.popleft().result()
        for t in tasks:
            yield t.result()

    receipts = {}
    with ThreadPoolExecutor(3) as pool:
        source = pending(pool)
        for start in range(0, len(rows), 128):
            path = out / f"{start:05}.zip"
            tmp = path.with_suffix(".tmp")
            with zipfile.ZipFile(tmp, "w") as z:
                for expected in rows[start : start + 128]:
                    r, x, y, xb, yb = next(source)
                    check(expected == r, "sample order")
                    if r["id"] in bank:
                        role, i, ref = bank[r["id"]]
                        ids, oldx, oldy = offsets[role, i // 128]
                        j = i % 128
                        check(
                            ids[j] == r["id"] and role == r["source_role"], "cached ID"
                        )
                        check(np.array_equal(x, oldx[j]), "cached RGB drift")
                        check(
                            np.array_equal((oldy[j] & 4) != 0, (y & 4) != 0)
                            and np.array_equal((oldy[j] & 7) == 7, y == 7),
                            "cached label drift",
                        )
                        previous += 1
                    z.writestr(r["id"] + ".x", xb)
                    z.writestr(r["id"] + ".y", yb)
            tmp.replace(path)
            receipts[path.name] = sha(path)
            print(path.name, previous, flush=True)
        check(next(source, None) is None, "extra records")
    check(previous == 1243, "historical overlap")
    write_json(
        out / "complete.json",
        dict(source=LIST_SHA, frames=len(rows), matched=previous, shards=receipts),
    )


if __name__ == "__main__":
    p = options()
    p.add_argument("--list", type=Path, required=True)
    p.add_argument("--destination", type=Path, required=True)
    build(p.parse_args())
