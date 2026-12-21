"""Experiment I/O. Image paths are deliberately separate from label paths."""

import csv
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

R = Path(os.environ["RUN"])
C = R / "00_control"
D = R / "01_dataset"
M = R / "02_baseline"
F = R / "03_features"
G = R / "04_gp"
S = R / "05_selection"
A = R / "06_analysis"
V = R / "07_figures"
B = R / "08_report"
SEED = 20261221
N = 20000
STEPS = 15000
SEEDS = (42, 43, 44)
SIZES = (50, 100, 250, 500, 1000, 1400)
BUDGETS = (5, 10, 20)
ROOT = Path(__file__).resolve().parents[3]
ROI = ROOT / "config/roi9_front_v1/regions.png"
cv2.setNumThreads(1)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(2**22):
            h.update(b)
    return h.hexdigest()


def digest(b):
    return hashlib.sha256(b).hexdigest()


def temp(p):
    return p.with_name(p.name + ".tmp")


def write(p, v):
    temp(p).write_text(
        json.dumps(v, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    temp(p).replace(p)


def read(p):
    return json.loads(p.read_text())


def rows(p, items):
    items = iter(items)
    first = next(items)
    with open(temp(p), "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(first))
        w.writeheader()
        w.writerow(first)
        w.writerows(items)
    temp(p).replace(p)


def readrows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def save(p, **kw):
    with open(temp(p), "wb") as f:
        np.savez(f, **kw)
    temp(p).replace(p)


def seal(p, paths, **kwargs):
    hashes = {str(f.relative_to(R)): sha(f) for f in paths}
    data = dict(sha256=hashes, **kwargs)
    if p.exists():
        check(read(p) == data, f"conflict at {p}")
    else:
        write(p, data)


def verify(p):
    data = read(p)
    for n, h in data["sha256"].items():
        check(sha(R / n) == h, "digest mismatch " + n)
    return data


def roi():
    check(
        sha(ROI) == "96871a98fc7ce4f268c4d9aacbc34603c720e4c7bf70964e5b238aa2375a9786",
        "ROI",
    )
    return cv2.imread(str(ROI), 0)[::2, ::2].copy()


def decode(b, gray=False):
    v = cv2.imdecode(np.frombuffer(b, np.uint8), 0 if gray else cv2.IMREAD_COLOR)
    check(
        v is not None and v.shape[:2] == (720, 1280),
        f"image geometry {getattr(v, 'shape', None)}",
    )
    return v


def image(b):
    im = cv2.resize(decode(b), (640, 360), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(
        cv2.copyMakeBorder(
            im, 12, 12, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        ),
        cv2.COLOR_BGR2RGB,
    )


def binary(b):
    raw = decode(b, True)
    small = cv2.resize(raw, (640, 360), interpolation=cv2.INTER_NEAREST)
    return (small > 1).astype(np.uint8), int(np.count_nonzero(raw > 1)), int(raw.max())


class Pictures:
    def __init__(self, split):
        self.split = split
        self.entries = readrows(D / (split + ".csv"))
        self.ids = np.array([e["id"] for e in self.entries])
        self.fp = None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        if self.fp is None:
            self.fp = open(D / (self.split + ".jpgs"), "rb")
        row = self.entries[i]
        self.fp.seek(int(row["offset"]))
        b = self.fp.read(int(row["size"]))
        check(digest(b) == row["sha256"], "jpeg corrupted " + row["id"])
        return image(b)
