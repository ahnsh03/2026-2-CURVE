"""Copy only independently verifiable B2 clips to a separate offline review."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

from b2_review_page import EPISODE_NAME, FRAME_NAME, export_review


def _file(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing file or symbolic link")
    return path


def _copy_clip(episode, output):
    if episode.is_symlink() or not EPISODE_NAME.fullmatch(episode.name):
        raise ValueError("invalid episode path")
    manifest = _file(episode / "clip.json")
    index = _file(episode / "frames.jsonl")
    clip = json.loads(manifest.read_text())
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    if not isinstance(clip, dict) or clip.get("version") != "rgb-review-clip-1":
        raise ValueError("missing clip receipt")
    if not rows or clip["frames"] != len(rows) or not clip["triggers"]:
        raise ValueError("empty, incomplete or unanchored clip")
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("invalid frame metadata")
    names = {row["image"] for row in rows}
    if len(names) != len(rows) or names != {f.name for f in episode.glob("*.jpg")}:
        raise ValueError("JPEG list mismatch")
    if sum(row["bytes"] for row in rows) != clip["original_jpeg_bytes"]:
        raise ValueError("clip byte count mismatch")
    hashes = {row["source_id"]: row["sha256"] for row in rows}
    if len(hashes) != len(rows):
        raise ValueError("duplicate source")
    for trigger in clip["triggers"]:
        if hashes[trigger["sample_id"]] != trigger["metadata"]["source_rgb_sha256"]:
            raise ValueError("trigger has no matching original")
    dest = output / episode.name
    dest.mkdir()
    last = -math.inf
    for row in rows:
        name = row["image"]
        at = row["receiver_elapsed_seconds"]
        if not FRAME_NAME.fullmatch(name) or not math.isfinite(at) or at < last:
            raise ValueError("invalid frame path or timestamp")
        last = at
        data = _file(episode / name).read_bytes()
        if (
            len(data) != row["bytes"]
            or hashlib.sha256(data).hexdigest() != row["sha256"]
        ):
            raise ValueError("JPEG hash or length mismatch")
        for key in ("review_score", "estimated_iou"):
            if row.get(key) is not None and not math.isfinite(row[key]):
                raise ValueError("nonfinite prediction")
        (dest / name).write_bytes(data)
    shutil.copyfile(index, dest / index.name)
    shutil.copyfile(manifest, dest / manifest.name)
    return len(rows)


def recover(session, destination):
    """Never resume an acquisition or create a receipt for an incomplete clip."""
    session = Path(session).resolve(strict=True)
    destination = Path(destination).resolve()
    root = session / "archive/events"
    if (
        not root.is_dir()
        or root.resolve() != root
        or destination.is_relative_to(session)
    ):
        raise ValueError("expected a B2 session and a new, separate output directory")
    destination.mkdir()
    archive = destination / "archive/events"
    archive.mkdir(parents=True)
    accepted, skipped = {}, {}
    for episode in sorted(root.glob("episode_*")):
        try:
            accepted[episode.name] = _copy_clip(episode, archive)
        except (
            ValueError,
            KeyError,
            TypeError,
            FileNotFoundError,
            OverflowError,
        ) as exc:
            # This directory belongs to our new export only.
            partial = archive / episode.name
            if partial.is_dir():
                shutil.rmtree(partial)
            skipped[episode.name] = str(exc)
    export_review(destination)
    report = dict(copied=accepted, skipped=skipped, review_only=True)
    (destination / "recovery.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(recover(args.session, args.destination)))
