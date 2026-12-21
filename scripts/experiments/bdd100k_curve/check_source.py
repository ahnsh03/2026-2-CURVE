"""Check image identities, independent of mirror-specific ZIP layout."""

import hashlib
import io
import json
import os
import struct
import zipfile
from collections import Counter
from pathlib import Path

import requests

base = Path(os.environ["DATA"]) / "archives"


def collect(z):
    items = {}
    for t in z.infolist():
        p = Path(t.filename)
        if "10k" in p.parts or "bdd100k_seg" in p.parts:
            continue
        if p.suffix.lower() != ".jpg":
            continue
        role = next((v for v in ("train", "val", "test") if v in p.parts), None)
        if role is None:
            continue
        key = role + "/" + p.name
        if key in items:
            raise ValueError("duplicate RGB ID")
        items[key] = (t.file_size, t.CRC)
    return items


def compare(slug, local, size):
    url = "https://www.kaggle.com/api/v1/datasets/download/" + slug
    path = base / (slug.split("/")[0] + ".central")
    if not path.exists():
        with requests.get(
            url, headers={"Range": f"bytes=-{size}"}, stream=True, timeout=60
        ) as r:
            if r.status_code != 206:
                raise ValueError("mirror needs HTTP range support")
            b = r.content
            if len(b) != size:
                raise ValueError("incomplete directory")
            path.write_bytes(b)
    b = path.read_bytes()

    # Offset-aware view of the tail. The ZIP64 locator stores an absolute offset.
    class Tail(io.BytesIO):
        offset = struct.unpack_from("<Q", b, -34)[0] - b.rfind(b"PK\x06\x06")

        def tell(self):
            return super().tell() + self.offset

        def seek(self, offset, whence=0):
            if whence == 0:
                offset -= self.offset
            return super().seek(offset, whence) + self.offset

    with zipfile.ZipFile(Tail(b)) as z:
        print(
            slug, len(z.filelist), [i for i in z.namelist() if i.endswith(".jpg")][:1]
        )
        other = collect(z)
    same = {k for k, v in local.items() if other.get(k) == v}
    data = dict(
        url=url,
        directory_sha256=hashlib.sha256(b).hexdigest(),
        mirror_count=len(other),
        local_count=len(local),
        match_count=len(same),
        matched_by_role=Counter(k.split("/")[0] for k in same),
        missing=len(local.keys() - other.keys()),
        extra=len(other.keys() - local.keys()),
        compared="path within split, byte count and CRC32",
    )
    print(data)
    return data


def confirm():
    with zipfile.ZipFile(base / "bdd100k_images_100k.zip") as z:
        local = collect(z)
    checks = [
        compare("marquis03/bdd100k", local, 10500000),
        compare("solesensei/solesensei_bdd100k", local, 18300000),
    ]
    if len(local) != 100000 or not all(d["match_count"] == 100000 for d in checks):
        raise ValueError("archive mismatch")
    (base / "rgb_sources.json").write_text(json.dumps(checks, indent=2))

    return checks


if __name__ == "__main__":
    confirm()
