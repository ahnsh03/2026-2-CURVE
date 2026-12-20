"""Secondary stop-line check on an existing, session-disjoint road list. No model selection."""

import csv
from pathlib import Path
import zipfile
import zlib
from functools import lru_cache

import numpy as np
import torch
from torch.utils.data import DataLoader

from archive_input import check, read, sha
from road_inputs import LIST_SHA
from eval_pair import load_net, save_rows, OUT, NAMES
from pair_metrics import aggregate
from build import write_json


class StopSet:
    def __init__(self, csv_path, root=OUT):
        check(sha(csv_path) == LIST_SHA, "road list")
        with csv_path.open() as f:
            self.rows = list(csv.DictReader(f))
        self.root = root / "road_inputs"
        receipt = read(self.root / "complete.json")
        check(
            receipt["source"] == LIST_SHA
            and receipt["frames"] == len(self.rows) == 1963
            and receipt["matched"] == 1243,
            "road inputs",
        )
        self.hashes = receipt["shards"]

    def __len__(self):
        return len(self.rows)

    @lru_cache(maxsize=1)
    def entries(self, start):
        name = f"{start:05}.zip"
        path = self.root / name
        check(sha(path) == self.hashes[name], "road block")
        with zipfile.ZipFile(path) as z:
            return {k: z.read(k) for k in z.namelist()}

    def __getitem__(self, index):
        blobs = self.entries(index // 128 * 128)
        r = self.rows[index]

        def unpack(ext):
            return np.frombuffer(zlib.decompress(blobs[r["id"] + ext]), "u1").copy()

        image = unpack(".x").reshape(384, 640, 3)
        target = unpack(".y").reshape(384, 640)
        check(np.sum(target == 7) == int(r["grid_px"]), "stopline support")
        return image, target


@torch.inference_mode()
def evaluate(ds, name):
    net, digest = load_net(name)
    rows = []
    for x, y in DataLoader(ds, batch_size=8, shuffle=False):
        x = x.cuda().permute(0, 3, 1, 2).float().mul_(1 / 255)
        p = net(x)[1].argmax(1) == 3
        y = y.cuda()
        valid = (y & 4) != 0
        t = (y & 3) == 3
        batch = torch.stack(
            [v.sum((1, 2)) for v in (p & t & valid, p & ~t & valid, ~p & t & valid)], 1
        )
        for tp, fp, fn in batch.cpu().tolist():
            row = ds.rows[len(rows)]
            rows.append(
                dict(
                    id=row["id"],
                    road=row["road"],
                    weather=row["weather"],
                    hour=row["hour"],
                    stop_tp=tp,
                    stop_fp=fp,
                    stop_fn=fn,
                )
            )
    dest = OUT / "scores" / name / "road_diagnostic"
    dest.mkdir(parents=True, exist_ok=True)
    save_rows(dest / "frames.csv", rows)
    stop = aggregate(rows, "stop")
    check(stop["positive_frames"] == 249, "support")
    write_json(
        dest / "summary.json",
        dict(
            name=name,
            checkpoint=digest,
            frames=len(rows),
            stop=stop,
            frames_sha256=sha(dest / "frames.csv"),
            by_road={
                road: aggregate([r for r in rows if r["road"] == road], "stop")
                for road in sorted({r["road"] for r in rows})
            },
        ),
    )
    print("Auxiliary stop", name, stop, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    ds = StopSet(Path("/road.csv"))
    for name in NAMES:
        evaluate(ds, name)
