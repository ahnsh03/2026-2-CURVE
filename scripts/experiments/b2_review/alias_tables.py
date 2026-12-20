"""Publish friendly column names from immutable control reports, preserving all numbers."""

import argparse
import json
from pathlib import Path

CATALOG = Path(__file__).resolve().parents[3] / "config/b2_models.json"


def publish(source, dest):
    if source.resolve() == dest.resolve():
        raise ValueError("separate the report from the original receipts")
    spec = json.loads(CATALOG.read_text())
    rec = json.loads((source / "results.json").read_text())["training"]
    if (rec["name"], rec["sha256"], rec["protocol"]) != (
        spec["recorded_id"],
        spec["checkpoint_sha256"],
        spec["protocol_sha256"],
    ):
        raise ValueError("unrelated training run")
    dest.mkdir(parents=True, exist_ok=True)
    for stem in (
        "comparison",
        "class_counts",
        "environments",
        "diagnostic_roads",
        "daylight",
    ):
        f = source / (stem + ".csv")
        text = f.read_bytes()
        before, after = spec["recorded_id"].encode(), spec["name"].encode()
        if before not in text or after in text:
            raise ValueError(f.name)
        (dest / f.name).write_bytes(text.replace(before, after))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    publish(**vars(p.parse_args()))
