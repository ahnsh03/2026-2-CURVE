"""Audit training caches and JPEG identity against the frozen local archives."""

import os
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
from bddio import D, R, check, digest, read, readrows, seal, sha, write
from review_plan import Q, FRESH

A = R / "24_report"
ARCH = Path(os.environ["DATA"]) / "archives"


def check_jpegs(archive):
    # First re-read source JPEG byte streams, then compare all study caches.
    by_name = {}
    for subset in ["train", "val"]:
        for item in readrows(D / (subset + "_all.csv")):
            by_name[f"100k/{subset}/{item['id']}.jpg"] = item
    found = set()
    with archive.open("rb", buffering=2**22) as fp, zipfile.ZipFile(fp) as z:
        for rec in sorted(z.infolist(), key=lambda f: f.header_offset):
            if rec.filename not in by_name:
                continue
            expected = by_name[rec.filename]
            check(rec.filename not in found, "duplicate archive item")
            raw = z.read(rec)
            check(
                int(expected["size"]) == len(raw) and digest(raw) == expected["sha256"],
                rec.filename,
            )
            found.add(rec.filename)
            if len(found) % 20000 == 0:
                print("RGB checked", len(found), time.strftime("%H:%M:%S"), flush=True)
    check(len(found) == len(by_name) == 80000, "RGB index differs")
    counts = {}
    for name in ("train", "dev", "qa", "gp", "val", FRESH):
        parts = D if name != FRESH else Q
        entries = readrows(parts / (name + ".csv"))
        split = "val" if name == "val" else "train"
        with (parts / (name + ".jpgs")).open("rb", buffering=2**22) as cache:
            for row in sorted(entries, key=lambda r: int(r["offset"])):
                path = f"100k/{split}/{row['id']}.jpg"
                check(cache.tell() == int(row["offset"]), path)
                payload = cache.read(int(row["size"]))
                check(digest(payload) == row["sha256"] == by_name[path]["sha256"], path)
            check(not cache.read(1), "trailing cache data")
        counts[name] = len(entries)
    return len(found), counts


def check_training(archive, maskname, folder):
    # Direct stride-2 subsampling is equivalent to the historical nearest-neighbor
    # operation for this exact geometry. It is not the val label resampling rule.
    index = readrows(D / "train.csv")
    with np.load(D / "train_labels.npz", allow_pickle=False) as labels:
        data = labels[maskname]
    check(len(index) == len(data) == 20000, "training count")
    area = 0
    with archive.open("rb", buffering=2**22) as fp, zipfile.ZipFile(fp) as z:
        pairs = [
            (i, z.getinfo(f"{folder}/train/{r['id']}.png")) for i, r in enumerate(index)
        ]
        for j, (k, rec) in enumerate(sorted(pairs, key=lambda v: v[1].header_offset)):
            pic = cv2.imdecode(
                np.frombuffer(z.read(rec), np.uint8), cv2.IMREAD_GRAYSCALE
            )
            check(pic.shape == (720, 1280), "mask resolution")
            mask = pic[::2, ::2] > 1
            check(np.array_equal(np.packbits(mask), data[k]), rec.filename)
            area += int(mask.sum())
            if (j + 1) % 5000 == 0:
                print(maskname, j + 1, time.strftime("%H:%M:%S"), flush=True)
    return {"matched": len(index), "positive_pixels": area}


def main():
    original = read(D / "sources.json")
    sources = {}
    for key in ["bdd100k_images_100k", "ll_seg_annotations", "da_seg_annotations"]:
        archive = ARCH / (key + ".zip")
        sources[key] = sha(archive)
        check(sources[key] == original[key]["sha256"], "archive differs " + key)
    n, counts = check_jpegs(ARCH / "bdd100k_images_100k.zip")
    lane = check_training(ARCH / "ll_seg_annotations.zip", "lane", "bdd_lane_gt")
    drive = check_training(ARCH / "da_seg_annotations.zip", "drive", "bdd_seg_gt")
    data = dict(
        archive_sha256=sources,
        jpeg_train_val=n,
        cache_counts=counts,
        cache_matches=sum(counts.values()),
        training_lane=lane,
        training_drive=drive,
        scope="JPEGs indexed by image ID. The two training mask caches use nearest interpolation. Evaluation uses linear interpolation in the independent recount.",
    )
    out = A / "raw_inputs.json"
    if out.exists():
        check(read(out) == data, "source drift")
    else:
        write(out, data)
    seal(
        A / "raw_inputs.done",
        [
            D / "sources.json",
            out,
            D / "train_labels.npz",
            *[
                D / (k + ".csv")
                for k in ("train_all", "val_all", "train", "dev", "qa", "gp", "val")
            ],
            Q / (FRESH + ".csv"),
        ],
    )
    print(data, flush=True)


if __name__ == "__main__":
    main()
