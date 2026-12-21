"""Join the fresh split to author masks and tags only after ranking is complete."""

import io
import json
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from bddio import C, D, binary, check, read, readrows, rows, save, seal, sha, verify
from role_plan import NEW, H, panel

KEYS = ("weather", "timeofday", "scene")


def tags(archive, ids):
    check(sha(archive) == read(C / "labels.done")["det20_sha"], "det metadata changed")
    known = set(ids)
    out = {}
    decoder = json.JSONDecoder()
    # Read the 456 MB array in bounded chunks and retain only three attributes.
    with (
        zipfile.ZipFile(archive) as z,
        z.open("bdd100k/labels/det_20/det_train.json") as f,
    ):
        stream = io.TextIOWrapper(f, encoding="utf-8")
        text = stream.read(1 << 20)
        pos = text.index("[") + 1
        while True:
            if len(text) - pos < 100000:
                text = text[pos:] + stream.read(1 << 20)
                pos = 0
            while text[pos] in " \r\t\n,":
                pos += 1
            if text[pos] == "]":
                break
            try:
                rec, end = decoder.raw_decode(text, pos)
            except json.JSONDecodeError:
                more = stream.read(1 << 20)
                if not more:
                    raise
                text += more
                continue
            pos = end
            k = Path(rec["name"]).stem
            if k in known:
                check(k not in out, "duplicate tag")
                out[k] = rec["attributes"]

    def norm(x):
        return x if x and x not in ("undefined", "unknown", "NA") else "unknown"

    rows(
        H / "metadata.csv",
        (
            dict(
                id=i,
                matched=int(i in out),
                **{k: norm(out.get(i, {}).get(k)) for k in KEYS},
            )
            for i in ids
        ),
    )
    return len(known) - len(out)


def read_lane(ids):
    src = Path(os.environ["DATA"]) / "archives/ll_seg_annotations.zip"
    check(
        sha(src) == read(D / "sources.json")["ll_seg_annotations"]["sha256"],
        "GT archive drift",
    )
    mask = np.empty((len(ids), 28800), np.uint8)
    with zipfile.ZipFile(src) as z:
        entries = {
            Path(t.filename).stem: t
            for t in z.infolist()
            if t.filename.endswith(".png") and Path(t.filename).parent.name == "train"
        }

        def convert(i):
            mask[i] = np.packbits(binary(z.read(entries[ids[i]]))[0])

        order = sorted(range(len(ids)), key=lambda i: entries[ids[i]].header_offset)
        with ThreadPoolExecutor(4) as pool:
            for j in range(0, len(ids), 500):
                list(pool.map(convert, order[j : j + 500]))
    return mask


def main():
    rank = verify(H / "rank.done")
    if (H / "truth.done").exists():
        verify(H / "truth.done")
        return
    check(rank["design"] == sha(H / "design.json"), "plan drift")
    verify(H / "plan.done")
    group, _ = panel()
    stored = readrows(H / f"{NEW}.csv")

    def seq(v):
        return [(r["id"], r["sha256"]) for r in v]

    check(seq(group) == seq(stored), "split selection mismatch")
    with np.load(H / f"{NEW}_scores.npz") as z:
        ids = z["ids"]
    np.testing.assert_array_equal(ids, [x["id"] for x in group])
    if not (H / "truth.npz").exists():
        start = time.time()
        check(start > rank["unix"], "label access order")
        mask = read_lane(ids)
        save(
            H / "truth.npz", ids=ids, lane=mask, opened=start, rank=sha(H / "rank.done")
        )
        del mask
    with np.load(H / "truth.npz") as f:
        np.testing.assert_array_equal(f["ids"], ids)
        check(
            f["opened"] > rank["unix"] and str(f["rank"]) == sha(H / "rank.done"),
            "invalid label stage",
        )
        opened = float(f["opened"])
    print("masks", len(ids), flush=True)
    missing = tags(Path(os.environ["DATA"]) / "archives/det20.zip", ids)
    verify(C / "labels.done")
    seal(
        H / "truth.done",
        [H / "metadata.csv", H / "truth.npz", H / "rank.done", C / "labels.done"],
        opened=opened,
        missing=missing,
        unix=time.time(),
    )
    print("missing metadata", missing, flush=True)


if __name__ == "__main__":
    main()
