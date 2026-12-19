"""Read frozen X, policy and manifest data. Evaluation labels live in a separate stage."""

import csv
from pathlib import Path

import numpy as np
from archive import PARENTS, Archive, check, read, sha

EXTRA = "pooled30-extra-r4-tn10k-20261210"
POOL = "pooled30-replay20k-s15k-20261210"
FOUR = PARENTS + ("GP3",)
EVAL = dict(zip(FOUR, ("R1", "R2", "R3", "TN")))


def setup(parser):
    for key in ("runs", "outputs", "work"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    return Source(args.runs, args.outputs), args.work, args


class Source(Archive):
    def __init__(self, runs, outputs):
        super().__init__(runs, outputs)
        self.extra = runs / EXTRA
        self.pool = runs / POOL
        self.tn_cfg = outputs / EXTRA.replace("-", "_") / "locked/protocol.json"
        self.tn = read(self.tn_cfg)
        self.tn_path = outputs / "transition_night_10k_20261210"
        self.pooled_protocol = outputs / POOL.replace("-", "_") / "locked/protocol.json"
        check(sha(self.pooled_protocol) == self.tn["parent_protocol"], self.pooled_protocol)
        for split in ("GP_fit", "GP_cal"):
            check(self.tn["roles_sha256"][split] == self.protocol["roles"][split]["sha256"], split)

    def root(self, m):
        return self.pool if m == "GP3" else self.bank

    def verify(self, m):
        if m != "GP3":
            return super().verify(m)
        root = self.pool / "selectors" / m
        rec = read(root / "complete.json")
        check(rec["protocol"] == self.tn["parent_protocol"], root)
        check(rec["parent"] == self.tn["parent_sha256"], root)
        for path, key in [
            (self.pool / "models/GP3/checkpoint.pt", "parent"),
            (root / "gp.npz", "sha256"),
            (root / "calibration.npz", "calibration"),
            (root / "membership.json", "members"),
        ]:
            check(sha(path) == rec[key], path)
            if key != "members":
                check(self.weights[str(path.relative_to(self.pool.parent))] == rec[key], path)
        return rec

    def rows(self, role):
        if role != "TN":
            return super().rows(role)
        source = self.tn_path / "candidate_manifest.csv"
        check(sha(source) == self.tn["files"]["/pool/candidate_manifest.csv"], source)
        with source.open() as stream:
            rows = list(csv.DictReader(stream))
        check(len(rows) == len({r["id"] for r in rows}) == 10000, source)
        return rows

    def prediction(self, parent, role, offset):
        if parent == "GP3":
            root = self.extra if role == "TN" else self.pool
            return root / "predictions" / parent / role / f"{offset:05}.npz"
        return super().prediction(parent, role, offset)

    def rgb(self, role, offset, ids):
        cache = (self.extra if role == "TN" else self.old) / "cache" / role
        key = f"{offset:05}"
        if role == "TN":
            meta = read(cache / (key + ".rgb.json"))
            check(meta["lock"] == self.tn["files"]["/pool/candidate_rgb.csv"], cache)
        else:
            meta = read(cache / (key + ".json"))
            check(meta["source"] == self.protocol["roles"][role]["sha256"], cache)
        check(meta["ids"] == ids, (role, offset))
        rgb = np.load(cache / (key + ".x.npy"))
        check(rgb.shape == (len(ids), 384, 640, 3) and rgb.dtype == np.uint8, cache)
        return rgb

    def count(self, m, role):
        if role in ("GP_fit", "GP_cal"):
            n = read(self.root(m) / "selectors" / m / "membership.json")[role]["pool_read"]
            if role == "GP_cal" and m != "GP3":
                return self.protocol["roles"][role]["rows"]
            return n
        return 10000 if role == "TN" else self.protocol["roles"][role]["rows"]
