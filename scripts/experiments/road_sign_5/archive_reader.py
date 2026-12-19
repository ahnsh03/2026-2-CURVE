"""Read indexed RGB/semantic PNGs from a Windows volume for the WSL cache builder."""

import concurrent.futures
import re
import struct
import sys
from pathlib import Path


def fetch(name):
    if not re.fullmatch(
        r"objects/sha256/[0-9a-f]{2}/[0-9a-f]{62}|"
        r"releases/project-collection-20261209/sources/project-outputs/"
        r"junction_dash_audit_20261207/full_release/masks/semantic/[0-9a-f]{2}/[0-9a-f]{64}\.png",
        name,
    ):
        raise ValueError(name)
    return (Path(sys.argv[1]) / name).read_bytes()


if __name__ == "__main__":
    with open(sys.argv[2], encoding="ascii") as f, concurrent.futures.ThreadPoolExecutor(10) as pool:
        for buf in pool.map(fetch, map(str.strip, f), buffersize=64):
            sys.stdout.buffer.write(struct.pack("<I", len(buf)))
            sys.stdout.buffer.write(buf)
