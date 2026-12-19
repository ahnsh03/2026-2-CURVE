"""Read-only layout and identity checks for 15K-NEW / CUM."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
DOCS = REPO / "docs/experiments"
BANK = "b0-40m-rd-gp-30m-15k-20261209"
OLD = "range40-cumulative-15k-20261209"
PARENTS = ("B0", "GP1", "GP2")
PRIMARY = REPO / "models/review/gp-cumulative-joint28-20261208/primary"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, context):
    if not condition:
        raise ValueError(f"Archive or experiment mismatch at {context}")


class Archive:
    def __init__(self, runs, outputs):
        self.bank = runs / BANK
        self.old = runs / OLD
        self.lock = outputs / OLD.replace("-", "_") / "locked"
        cfg = outputs / BANK.replace("-", "_") / "locked/protocol.json"
        self.protocol = read(cfg)
        self.digest = sha(cfg)
        check(sha(self.lock / "protocol.json") == self.protocol["prior_protocol_sha256"], cfg)
        with (DOCS / "study-index/weights.csv").open() as stream:
            self.weights = {
                r["relative_path"]: r["sha256"]
                for r in csv.DictReader(stream)
                if r["storage_root"] == "runs"
            }

    def verify(self, parent):
        root = self.bank / "selectors" / parent
        rec = read(root / "complete.json")
        path = self.bank / "models" / parent / "checkpoint.pt"
        check(self.digest == rec["protocol"], root)
        for p, key in [
            (path, "parent"),
            (root / "gp.npz", "sha256"),
            (root / "calibration.npz", "calibration"),
            (root / "membership.json", "members"),
        ]:
            digest = sha(p)
            check(digest == rec[key], p)
            if key != "members":
                check(digest == self.weights[str(p.relative_to(self.bank.parent))], p)
        return rec

    def roles(self, parent):
        membership = read(self.bank / "selectors" / parent / "membership.json")
        for role in ("GP_fit", "GP_cal"):
            yield role, membership[role]["pool_read"]
        yield f"R{PARENTS.index(parent) + 1}", 15000

    def rows(self, role):
        path = self.lock / (role + ".jsonl")
        spec = self.protocol["roles"][role]
        check(sha(path) == spec["sha256"], path)
        with path.open() as stream:
            rows = [json.loads(line) for line in stream]
        check(len(rows) == len({r["id"] for r in rows}) == spec["rows"], path)
        return rows

    def prediction(self, parent, role, offset):
        root = self.old if parent == "B0" else self.bank
        return root / "predictions" / parent / role / f"{offset:05}.npz"

    def shards(self, parent, role, n, digest, truth=False):
        keys = ("counts", "visible", "raw") if truth else ("x", "env")
        data = {key: [] for key in keys}
        for offset in range(0, n, 128):
            path = (
                self.bank / "truth" / parent / role / f"{offset:05}.npz"
                if truth
                else self.prediction(parent, role, offset)
            )
            with np.load(path) as z:
                check(str(z["parent"]) == digest, path)
                for key in keys:
                    a = z[key]
                    check(len(a) == min(128, self.protocol["roles"][role]["rows"] - offset), path)
                    data[key].append(a)
        return {key: np.concatenate(v)[:n] for key, v in data.items()}
