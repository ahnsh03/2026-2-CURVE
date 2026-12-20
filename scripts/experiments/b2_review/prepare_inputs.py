"""Create RGB-only views on the cache volume. Keep all candidate labels unmounted."""

import os
import sys
from pathlib import Path


def prepare(cache, dest):
    for role, n in (("GP_cal", 3815), ("R1", 15000)):
        target = dest / role
        target.mkdir(exist_ok=True, parents=True)
        suffixes = [".json", ".s.npy"]
        if role == "R1":
            suffixes.append(".x.npy")
        names = {f"{i:05}" + s for s in suffixes for i in range(0, n, 128)}
        for name in sorted(names):
            src = cache / role / name
            link = target / name
            if not link.exists():
                os.link(src, link)
            if link.is_symlink() or not link.samefile(src):
                raise ValueError(name)
        if {f.name for f in target.iterdir()} != names:
            raise ValueError(role)
    if {f.name for f in dest.iterdir()} != {"GP_cal", "R1"}:
        raise ValueError("unexpected additional input")


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
