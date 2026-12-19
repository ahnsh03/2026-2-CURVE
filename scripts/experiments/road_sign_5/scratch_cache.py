"""Build verified, resumable 256-frame shards from the pinned release. Run on WSL."""

import argparse
import concurrent.futures
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import subprocess
import sys
import time

import cv2
import numpy as np

from prepare import WEATHER, check, digest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "ros/src/data_collection/src"))
from data_collection.mask_baker import OFFICIAL_PALETTE_RGB, semantic_policy_masks  # noqa: E402

POLICY_FILE = ROOT / "config/perception_target_policy_v3_actor_negative.json"
check(
    digest(POLICY_FILE) == "21521b2b87962bdfdc8c616221826616f4691431689088a2b33c960bb85f75e7", "policy"
)
POLICY = json.loads(POLICY_FILE.read_text())
INDEX = "966b6d621759ac5973faeb5d9e82753b6d78544ccf335d67c44261e4a0c3bc2f"
SIZES = dict(
    train_candidates=77959, dev_environment=1260, dev_road=3436, test_environment=2160, test_road=2954
)
SHARD = 256
FRAME = 360 * 640 * 4
cv2.setNumThreads(1)


def read(path):
    with gzip.open(path, "rt", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def inventory(src, index):
    with index.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == INDEX, "wrong release index")
    audit = {(r["split"], r["id"]): r for r in read(src / "road_sign_audit/pixels_by_frame.csv.gz")}
    rows = {}
    for role, size in SIZES.items():
        group = list(read(src / (role + ".csv.gz")))
        check(len(group) == size, role)
        for i, r in enumerate(group):
            k = r["split"], r["id"]
            v = audit.pop(k)
            check(
                v["role"] == role
                and all(r[t] == v[t] for t in ("rgb", "road", "session", "weather", "hour")),
                k,
            )
            r.update(
                role=role,
                idx=i,
                px=int(v["px"]),
                sem_sha=v["sem_sha"],
                cell=24 * WEATHER.index(r["weather"]) + int(r["hour"]),
            )
            rows[k] = r
    check(not audit and len(rows) == sum(SIZES.values()), "audit coverage")
    db = sqlite3.connect(index.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    for s, i, h, im, sem, sha in db.execute(
        "SELECT split,sample_id,rgb_sha,image,source_target,target_sha FROM frames WHERE view='front'"
    ):
        if (s, i) in rows:
            r = rows[s, i]
            check(h == r["rgb"] and sha == r["sem_sha"], i)
            r.update(image=im, sem=sem)
    db.close()
    check(all("image" in r for r in rows.values()), "unindexed pair")
    return list(rows.values())


def decode(data, sha):
    check(hashlib.sha256(data).hexdigest() == sha, sha)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    check(img is not None and img.shape == (720, 1280, 3), sha)
    return img


def pack(item):
    r, raw, target = item
    rgb = cv2.cvtColor(decode(raw, r["rgb"]), cv2.COLOR_BGR2RGB)
    h = hashlib.sha256(np.asarray(rgb.shape, dtype=np.int64).tobytes())
    h.update(rgb)
    check(h.hexdigest() == r["pixel"], ("pixel", r["rgb"], h.hexdigest(), r["pixel"]))
    small = cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_AREA)
    sem = decode(target, r["sem_sha"])[::2, ::2].copy()
    mask = np.zeros((360, 640), np.uint8)
    ids = {**POLICY["targets"]["road_marking"]["class_values"], "road_sign": 4}
    for name in POLICY["targets"]["drivable"]["positive_classes"]:
        bgr = OFFICIAL_PALETTE_RGB[name][::-1]
        cv2.copyTo(np.full_like(mask, 8 + ids.get(name, 0)), cv2.inRange(sem, bgr, bgr), mask)
    check(cv2.countNonZero(cv2.inRange(mask, 12, 12)) == r["px"], r["sem"])
    if r["idx"] % SHARD == 0:
        ref = semantic_policy_masks(sem, POLICY)
        ref["road_marking"][(sem == OFFICIAL_PALETTE_RGB["road_sign"][::-1]).all(axis=2)] = 4
        check(np.array_equal(mask, 8 * ref["drivable"] + ref["road_marking"]), "mask drift")
    return small.tobytes() + mask.tobytes()


def stream(args, todo):
    path = args.plan / "read-list.txt"
    with path.open("w", encoding="ascii") as f:
        for _, group in todo:
            for r in group:
                print(r["image"], r["sem"], sep="\n", file=f)
    win = subprocess.check_output(["wslpath", "-w", str(path.resolve())], text=True).strip()
    script = Path(__file__).with_name("archive_reader.py").read_text()
    with subprocess.Popen(
        [args.python, "-I", "-B", "-c", script, args.archive, win],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
    ) as proc:

        def message():
            (n,) = struct.unpack("<I", proc.stdout.read(4))
            check(0 < n <= 8_000_000, n)
            data = proc.stdout.read(n)
            check(len(data) == n, "short read")
            return data

        try:
            for _, group in todo:
                for r in group:
                    yield r, message(), message()
            check(proc.wait() == 0, "Windows reader")
        finally:
            if proc.poll() is None:
                proc.kill()


def main():
    p = argparse.ArgumentParser()
    for name in ("src", "index", "plan", "cache"):
        p.add_argument(name, type=Path)
    p.add_argument("--python", required=True)
    p.add_argument("--archive", required=True, help="Windows path to the source dataset")
    a = p.parse_args()
    a.plan.mkdir(exist_ok=True, parents=True)
    a.cache.mkdir(exist_ok=True, parents=True)
    rows = inventory(a.src, a.index)
    manifest = a.plan / "pairs.jsonl"
    payload = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows)
    if manifest.exists():
        check(manifest.read_text() == payload, "manifest changed")
    else:
        manifest.write_text(payload)
    del payload
    meta = dict(
        index=INDEX,
        pairs=digest(manifest),
        policy=digest(POLICY_FILE),
        format="rgb-hwc-u8+target-u8-drive-bit3-v1",
        shard=SHARD,
        sizes=SIZES,
    )
    header = a.cache / "identity.json"
    if header.exists():
        check(json.loads(header.read_text()) == meta, "cache identity changed")
    else:
        header.write_text(json.dumps(meta))
    hashes, todo = {}, []
    start = 0
    for role, n in SIZES.items():
        for i in range(0, n, SHARD):
            chunk = rows[start + i : start + min(i + SHARD, n)]
            out = a.cache / f"{role}-{i // SHARD:04d}.bin"
            receipt = out.with_suffix(".sha256")
            if receipt.exists() and out.exists() and out.stat().st_size == len(chunk) * FRAME:
                with out.open("rb") as f:
                    sha = hashlib.file_digest(f, "sha256").hexdigest()
                if sha == receipt.read_text().strip():
                    hashes[out.name] = sha
                    continue
            todo.append((out, chunk))
        start += n
    count = sum(len(c) for _, c in todo)
    check(shutil.disk_usage(a.cache).free > count * FRAME + 8 * 2**30, "insufficient disk space")
    print("pairs pending", count, "verified shards", len(hashes), flush=True)
    start = time.monotonic()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(10) as pool:
        results = pool.map(pack, stream(a, todo), buffersize=48) if count else iter(())
        for out, group in todo:
            tmp = out.with_suffix(".partial")
            h = hashlib.sha256()
            with tmp.open("wb") as f:
                for _ in group:
                    buf = next(results)
                    h.update(buf)
                    f.write(buf)
                f.flush()
                os.fsync(f.fileno())
            tmp.replace(out)
            hashes[out.name] = h.hexdigest()
            out.with_suffix(".sha256").write_text(h.hexdigest())
            done += len(group)
            print(
                out.name,
                done,
                count,
                round(done / (time.monotonic() - start), 2),
                "pairs/s",
                flush=True,
            )
        check(next(results, None) is None, "extra data")
    (a.plan / "cache.json").write_text(json.dumps(dict(**meta, hashes=hashes), sort_keys=True))
    print("CACHE COMPLETE", len(rows), flush=True)


if __name__ == "__main__":
    main()
