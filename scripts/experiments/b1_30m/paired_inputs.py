"""Read ordered v2 RGB and masks without duplicating the image bank."""

from pathlib import Path
import json
import zipfile
import numpy as np
from archive_input import check, read, sha
from inputs import audited_shards, read_input
from masks import grid_from_bytes

LABELS = Path("/labels")
RGB = Path("/rgb")
LOCKED = Path("/locked")
LIST = Path("/views/b0_same.jsonl")
DATA_ID = "ba9cf39c2ed58ced4fef1972760609f898b4b9af9d1e86557015be3e16358848"
BASE_ID = "848fe4ab9685bbd0f07d4335ca03cefe84cd4a806decadb5d5aaf915cd8dbc68"


class PairedInputs:
    """One copy of the compressed label stream, read-only RGB memmaps."""

    def __init__(self, role):
        check(role in ("B0", "fixed_test", "B0_validation"), "unexpected split")
        check(
            (LABELS / "_SUCCESS").read_text().strip() == DATA_ID, "expected sealed v2"
        )
        shards = audited_shards(LABELS, DATA_ID)
        protocol = read(LABELS / "protocol.json")
        check(protocol["side_rule"] == "ego_xy_radius_30m", "side projection")
        path = LOCKED / (role + ".jsonl")
        check(sha(path) == protocol["inputs"][role], role)
        with path.open() as f:
            self.rows = [
                dict(json.loads(line), role=role, index=i) for i, line in enumerate(f)
            ]
        if role == "B0":
            with LIST.open() as f:
                for i, (r, s) in enumerate(
                    zip(self.rows, map(json.loads, f), strict=True)
                ):
                    check(
                        s["position"] == s["index"] == i
                        and r["id"] == s["id"]
                        and r["rgb_sha"] == s["rgb_sha"],
                        "B0 identity",
                    )
        self.role = role
        self.images = []
        self.grids = []
        self.classes = 5
        for start in range(0, len(self), 128):
            rows = self.rows[start : start + 128]
            path = LABELS / role / f"{start:05}.zip"
            check(
                sha(path) == shards[path.relative_to(LABELS).as_posix()], "label hash"
            )
            stem = RGB / role / f"{start:05}"
            rgb_info = read(stem.with_suffix(".json"))
            check(
                rgb_info["source"] == protocol["inputs"][role]
                and rgb_info["ids"] == [r["id"] for r in rows],
                "RGB order",
            )
            rgb = np.load(stem.with_suffix(".x.npy"), mmap_mode="r")
            check(
                rgb.shape == (len(rows), 384, 640, 3) and rgb.dtype == np.uint8,
                "RGB type",
            )
            self.images.append(rgb)
            with zipfile.ZipFile(path) as z:
                meta = map(json.loads, z.read("frames.jsonl").splitlines())
                for j, (m, r) in enumerate(zip(meta, rows, strict=True)):
                    check(
                        m["index"] == r["index"]
                        and m["id"] == r["id"]
                        and m["rgb_sha"] == r["rgb_sha"]
                        and m["member"] == f"{j:03}",
                        "mask order",
                    )
                    self.grids.append(z.read(m["member"] + ".grid.z"))
        check(len(self.grids) == len(self), role)
        print(
            role,
            len(self),
            "records verified",
            sum(map(len, self.grids)),
            "compressed bytes",
            flush=True,
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        image = self.images[i // 128][i % 128].copy()
        return image, grid_from_bytes(self.grids[i], self.classes)

    def verify(self):
        for self.classes in (4, 5):
            for i in (0, 1, 2, 127, 128, len(self) - 1):
                x, g = read_input(LABELS, RGB, self.rows[i], i, self.classes)
                a, b = self[i]
                check(
                    np.array_equal(a, x.numpy()) and np.array_equal(b, g.numpy()),
                    "loader parity",
                )
        print("Parity check passed for both heads", flush=True)


if __name__ == "__main__":
    for role in ("B0", "B0_validation", "fixed_test"):
        PairedInputs(role).verify()
