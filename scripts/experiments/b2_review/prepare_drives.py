"""Make a local RGB-only hardlink view for the recorder rehearsal."""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path


def main(source, dest):
    dest.mkdir(exist_ok=True)
    runs = {}
    for name in ("straight1", "bend", "junction", "merge"):
        folder = source / "post" / name
        path = folder / "pairs.csv"
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != json.loads((folder / "pairs.json").read_text())["manifest_sha256"]
        ):
            raise ValueError(name)
        rows = []
        for row in csv.DictReader(path.read_text().splitlines()):
            stamp = int(row["rgb_stamp_ns"])
            src = source / "captures" / name / f"rgb_{stamp}.bin"
            local = dest / f"{name}_{stamp}.jpg"
            if not local.exists():
                os.link(src, local)
            if not src.samefile(local):
                raise ValueError(name)
            rows.append(
                dict(
                    file=local.name,
                    sha256=row["rgb_sha256"],
                    stamp=stamp,
                    sec=float(row["sec"]),
                )
            )
        runs[name] = rows
    (dest / "manifest.json").write_text(json.dumps(runs, indent=1))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
