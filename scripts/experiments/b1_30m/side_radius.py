"""B1 v2. Correct the two side views in vehicle XY without touching front labels."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import lru_cache
import json
import os
from pathlib import Path
import time
import zipfile
import zlib

import numpy as np

from archive_input import LOCK, Study, check, options, read, sha, stream
from build import CHUNK, counts, write_json
from masks import Recipe, decode, encode, grid_from_bytes, letterbox, targets

SIDES = ("left", "right")
RULE = "ego_xy_radius_30m"
PARTS = ("train.png", "eval_valid.png", "grid.z")


class SideRecipe(Recipe):
    @lru_cache(maxsize=2)
    def rays(self, view):
        """Optical Z codes to vehicle x (forward), y (left) in metres per code."""
        cam = self.cameras[view]
        check(view in SIDES and cam["max_depth"] == 100 and cam["rpy"][0] == 0, view)
        w, h = cam["size"]
        pitch, yaw = np.deg2rad(cam["rpy"][1:])
        f = w / 2 / np.tan(np.deg2rad(cam["h_fov"] / 2))
        u = (np.arange(w) - w / 2) / f
        v = (np.arange(h)[:, None] - h / 2) / f
        forward = np.cos(pitch) - v * np.sin(pitch)
        scale = cam["max_depth"] / 255
        ax = (forward * np.cos(yaw) + u * np.sin(yaw)) * scale
        ay = (forward * np.sin(yaw) - u * np.cos(yaw)) * scale
        return ax, ay

    def xy(self, depth, view):
        x, y, _ = self.cameras[view]["xyz"]
        ax, ay = self.rays(view)
        check(depth.shape == ax.shape and depth.dtype == np.uint8, "depth geometry")
        return x + depth * ax, y + depth * ay

    def inside(self, depth, view, limit=30):
        if view == "front":
            return super().inside(depth, view, limit)
        x, y = self.xy(depth, view)
        return (depth > 0) & (x * x + y * y <= limit**2)


def compare(recipe, view, d, ids):
    """Use all native marking pixels, including those ignored under the old policy."""
    old = Recipe.inside(recipe, d, view)
    xy = recipe.xy(d, view)
    x, y = xy
    dist2 = x * x + y * y
    circle = (d > 0) & (dist2 <= 900)
    marking = (ids > 0) & (ids < 255)
    region = marking & (d > 0)
    near = region & (dist2 <= 100)
    box = region & (np.abs(x) <= 30) & (np.abs(y) <= 30)
    added = marking & circle & ~old
    removed = marking & old & ~circle

    def px(m):
        return int(np.count_nonzero(m))

    stats = dict(
        markings=px(marking),
        unknown=px(marking & (d == 0)),
        near=px(near),
        near_missed=px(near & ~old),
        restored=px(added),
        removed=px(removed),
        old=px(marking & old),
        radial=px(marking & circle),
        box=px(box),
        box_outside=px(box & ~circle),
    )
    check(
        stats["old"] + stats["restored"] - stats["removed"] == stats["radial"],
        "support",
    )
    return old, circle, stats


def update(recipe, sample, original):
    r, s, d, _ = sample
    meta, previous, valid, packed = original
    dep = decode(d)
    ids = recipe.semantic(decode(s))
    old, inside, stats = compare(recipe, r["view"], dep, ids)
    check(
        np.array_equal(decode(valid) > 0, old)
        and np.array_equal(decode(previous), targets(ids, old)[0]),
        ("v1 parity", r["id"]),
    )
    train, ev = targets(ids, inside)
    planes = grid_from_bytes(packed)
    check(not planes[5].any(), "unexpected side visibility labels")
    grid = letterbox(train, 255)
    planes[0] = np.where(grid == 255, 0, grid)
    planes[1] = grid != 255
    planes[2] = letterbox(ev.astype("u1"))
    check(
        counts(ids) == meta["raw"]
        and not np.any((dep == 0) & (ids > 0) & (train != 255)),
        r["id"],
    )
    meta.update(
        train=counts(train),
        grid=counts(grid),
        eval_pixels=int(ev.sum()),
        grid_eval_pixels=int(planes[2].sum()),
        distance_audit=stats,
    )
    return (
        meta,
        encode(train),
        encode(ev.astype("u1") * 255),
        zlib.compress(planes, 1),
    )


def get_original(z, meta):
    return (meta, *(z.read(meta["member"] + "." + key) for key in PARTS))


def write_block(path, chunk, src, fingerprint, items, pool, recipe):
    tmp = path.with_suffix(".partial")
    with zipfile.ZipFile(src) as z:
        meta = list(map(json.loads, z.read("frames.jsonl").splitlines()))
        check(len(meta) == len(chunk), "block size")
        batch = []
        for row, m in zip(chunk, meta):
            check(
                row["id"] == m["id"]
                and row["target_sha"] == m["target_sha"]
                and row["depth_sha"] == m["depth_sha"],
                m["id"],
            )
            original = get_original(z, m)
            if row["view"] == "front":
                batch.append((original, None))
            else:
                sample = next(items)
                check(sample[0]["id"] == m["id"], "source order")
                batch.append((None, pool.submit(update, recipe, sample, original)))
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for original, job in batch:
            record, *data = original if job is None else job.result()
            for key, blob in zip(PARTS, data):
                z.writestr(record["member"] + "." + key, blob)
        z.writestr(
            "frames.jsonl",
            "".join(json.dumps(m, separators=(",", ":")) + "\n" for m in meta),
        )
    tmp.replace(path)
    write_json(
        path.with_suffix(".json"),
        dict(
            recipe=fingerprint,
            ids=[r["id"] for r in chunk],
            sha256=sha(path),
            size=path.stat().st_size,
        ),
    )


def derive(args):
    parent, root = args.parent, args.destination
    parent_hash = sha(parent / "dataset.json")
    check((parent / "_SUCCESS").read_text().strip() == parent_hash, "unsealed parent")
    data = read(parent / "dataset.json")
    proto = read(parent / "protocol.json")
    check(
        data["protocol"] == sha(parent / "protocol.json")
        and proto["lock"] == LOCK
        and "side_rule" not in proto,
        "requires original B1 masks",
    )
    for name, digest in proto["files"].items():
        check(sha(Path(__file__).with_name(name)) == digest, "original recipe changed")
    study = Study(args)
    recipe = SideRecipe(study.source / "recipe")
    rows = study.rows("B0")
    check(
        len(rows) == 26001 and sum(r["view"] in SIDES for r in rows) == 17334,
        "B0 views",
    )
    proto.update(
        parent_dataset=parent_hash,
        side_rule=RULE,
        front_rule="front_optical_z_30m",
        release="b1-side-radius-v2",
        radius_m=30,
    )
    proto["files"]["side_radius.py"] = sha(Path(__file__))
    root.mkdir(parents=True, exist_ok=True)
    path = root / "protocol.json"
    if not path.exists():
        write_json(path, proto)
    check(read(path) == proto, "destination has another protocol")
    fingerprint = sha(path)
    todo = []
    for rel, digest in data["sha256"].items():
        src, dst = parent / rel, root / rel
        check(sha(src) == digest, rel)
        dst.parent.mkdir(exist_ok=True)
        receipt = dst.with_suffix(".json")
        if receipt.exists():
            stamp = read(receipt)
            check(stamp["recipe"] == fingerprint and sha(dst) == stamp["sha256"], rel)
            continue
        if dst.parent.name == "B0":
            start = int(dst.stem)
            todo.append((dst, rows[start : start + CHUNK], src))
        else:
            # Sealed immutable, front-only roles. Never edit a linked file in place.
            if not dst.exists():
                os.link(src, dst)
            check(os.path.samefile(src, dst) and sha(dst) == digest, rel)
            write_json(
                receipt, dict(read(src.with_suffix(".json")), recipe=fingerprint)
            )
    sides = [r for _, chunk, _ in todo for r in chunk if r["view"] in SIDES]
    if not sides:
        return
    print("B0 side views to process", len(sides), flush=True)
    with (
        closing(stream(args, sides)) as items,
        ThreadPoolExecutor(args.workers) as pool,
    ):
        for n, (dst, chunk, src) in enumerate(todo, 1):
            write_block(dst, chunk, src, fingerprint, items, pool, recipe)
            if n == 1 or n % 16 == 0 or n == len(todo):
                print(time.strftime("%T"), n, len(todo), flush=True)
        check(next(items, None) is None, "unused frames")


if __name__ == "__main__":
    p = options()
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--destination", type=Path, required=True)
    derive(p.parse_args())
