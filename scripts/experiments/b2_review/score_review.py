"""Attach audited v2 GT to an immutable selection, preserving ambiguous-row counts."""

import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from archive_input import check, read, sha
from build import write_json
from dataset import measure_frame
from infer import ID, SOURCE, WORK
from inputs import audited_shards
from masks import grid_from_bytes
from paired_inputs import DATA_ID, LABELS, LOCKED
from study import targets

from quality_estimation.spatial_features import SpatialProfile


def verify():
    sealed = read(WORK / "sealed.json")
    check(sealed["identity"] == ID, "identity")
    for base, section in [(WORK, "files"), (Path(__file__).parent, "code")]:
        for file, s in sealed[section].items():
            check(sha(base / file) == s, file)
    p = dict(np.load(WORK / "predictions.npz"))
    plans = dict(np.load(WORK / "selections.npz"))
    check(
        np.array_equal(plans.pop("ids"), p["ids"])
        and list(plans) == sealed["policies"],
        "plan",
    )
    return p, plans


def attach(ids):
    source = LOCKED / "R1.jsonl"
    check(sha(source) == SOURCE["R1"], "R1 manifest")
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    check([r["id"] for r in rows] == ids.tolist(), "R1 order")
    check((LABELS / "_SUCCESS").read_text().strip() == DATA_ID, "v2 receipt")
    shards = audited_shards(LABELS, DATA_ID)
    recipe = read(LABELS / "protocol.json")
    check(
        recipe["inputs"]["R1"] == SOURCE["R1"] and recipe["radius_m"] == 30, "R1 masks"
    )
    roi = SpatialProfile.load().native[::2, ::2]
    files = read(WORK / "inference.json")["files"]
    cv2.setNumThreads(1)

    def one(off):
        path = LABELS / "R1" / f"{off:05}.zip"
        block = WORK / "blocks" / f"{off:05}.npz"
        check(
            sha(block) == files[block.name] and sha(path) == shards["R1/" + path.name],
            "shard",
        )
        with np.load(block) as data, zipfile.ZipFile(path) as z:
            batch = ids[off : off + 128]
            meta = [json.loads(line) for line in z.read("frames.jsonl").splitlines()]
            check(
                np.array_equal(data["ids"], batch)
                and [r["id"] for r in meta] == batch.tolist(),
                "paired IDs",
            )
            stats = []
            for j, pred in enumerate(data["pred"]):
                g = grid_from_bytes(z.read(f"{j:03}.grid.z"))
                packed = np.where(g[0] == 4, 0, g[0]) | (g[2] << 2) | (g[5] << 5)
                stats.append(measure_frame((packed, pred), roi))
            return stats

    stats = []
    with ThreadPoolExecutor(5) as workers:
        for i, s in enumerate(workers.map(one, range(0, len(ids), 128))):
            stats.extend(s)
            if i % 20 == 0:
                print("graded", len(stats))
    pack = {
        k: np.stack(v)
        for k, v in zip(("raw", "visible", "counts"), zip(*stats), strict=True)
    }
    y, valid, flags = targets(pack)
    aux = {
        k: np.array([r[k] for r in rows])
        for k in ("weather", "hour", "session", "road")
    }
    h = aux["hour"].astype(int)
    period = np.select(
        [(h >= 8) & (h <= 15), (h <= 4) | (h >= 19)],
        ["day", "night"],
        default="transition",
    )
    check(len(y) == 15000 and np.isfinite(y[:, 0]).any(), "labels")
    np.savez_compressed(
        WORK / "truth.npz",
        ids=ids,
        period=period,
        y=y,
        eligible=valid,
        **flags,
        **aux,
        **pack,
    )
    write_json(
        WORK / "scored.json",
        dict(
            mask=DATA_ID,
            seal=sha(WORK / "sealed.json"),
            code=sha(Path(__file__)),
            truth=sha(WORK / "truth.npz"),
            critical=int(flags["critical"].sum()),
            eligible=int(valid.sum()),
        ),
    )
    print("complete", len(ids))


if __name__ == "__main__":
    p, _ = verify()
    attach(p["ids"])
