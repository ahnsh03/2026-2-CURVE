"""Read the audited B1 grid with existing RGB inputs. No implicit dataset fallback."""

from functools import lru_cache
from pathlib import Path
import json
import zipfile
import numpy as np
import torch

from archive_input import check, read, sha
from masks import NAMES, PLANES, grid_from_bytes
from twinlite_morai import ROAD_MARKING_TASK, ROAD_MARKING_5C_TASK


def spec(classes):
    check(classes in (4, 5), "expected the 4C control or 5C model")
    task = ROAD_MARKING_TASK if classes == 4 else ROAD_MARKING_5C_TASK
    check(tuple(task.class_names["road_marking"]) == NAMES[:classes], "task labels")
    return task


def training_targets(planes):
    check(planes.ndim == 4 and planes.shape[1] == len(PLANES), "B1 mask planes")
    target = {"road_marking": planes[:, 0].long(), "drivable": planes[:, 3].long()}
    valid = {"road_marking": planes[:, 1].bool(), "drivable": planes[:, 4].bool()}
    return target, valid


@lru_cache(maxsize=16)
def rgb_block(stem):
    return read(stem.with_suffix(".json"))["ids"], np.load(
        stem.with_suffix(".x.npy"), mmap_mode="r"
    )


@lru_cache(maxsize=2)
def audited_shards(root, receipt):
    check(receipt == sha(root / "dataset.json"), "incomplete dataset")
    dataset = read(root / "dataset.json")
    check(sha(root / "protocol.json") == dataset["protocol"], "B1 recipe mismatch")
    return dataset["sha256"]


@lru_cache(maxsize=512)
def verify_shard(path, expected, mtime_ns):
    check(sha(path) == expected, f"modified B1 shard {path.name}")


def read_input(root, rgb_root, row, position, classes, *, audit_only=False):
    """position is in the selected role. index in the manifest resolves the original RGB bank."""
    root, rgb_root = Path(root), Path(rgb_root)
    role, key = row["role"], row["id"]
    check(position >= 0 and row["index"] >= 0, "invalid position")
    off, member = divmod(position, 128)
    path = root / role / f"{off * 128:05}.zip"
    if not audit_only:
        checksums = audited_shards(root, (root / "_SUCCESS").read_text().strip())
        verify_shard(path, checksums[path.relative_to(root).as_posix()], path.stat().st_mtime_ns)
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read("frames.jsonl").splitlines()[member])
        check(meta["id"] == key and meta["index"] == row["index"], "mask ID")
        check(
            meta["rgb_sha"] == row["rgb_sha"] and meta["member"] == f"{member:03}",
            "RGB hash",
        )
        grid = grid_from_bytes(z.read(meta["member"] + ".grid.z"), classes)
    start, idx = divmod(row["index"], 128)
    ids, rgb = rgb_block(rgb_root / role / f"{start * 128:05}")
    check(ids[idx] == key and rgb[idx].shape == (384, 640, 3), "RGB cache ID or size")
    return torch.from_numpy(rgb[idx].copy()), torch.from_numpy(grid)
