"""Unlock new evaluation masks only after all score lists and learning curves are fixed."""

import io
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
from bddio import C, D, R, check, read, readrows, save, seal, sha, verify
from medium_plan import U
from medium_rank import count, ground
from review_inputs import load
from review_plan import CASES, FRESH, Q
from role_truth import KEYS


def attributes(ids):
    path = Path(os.environ["DATA"]) / "archives" / "det20.zip"
    check(sha(path) == read(C / "labels.done")["det20_sha"], "metadata hash")
    wanted = set(ids)
    items = {}
    decoder = json.JSONDecoder()
    with (
        zipfile.ZipFile(path) as z,
        z.open("bdd100k/labels/det_20/det_train.json") as f,
    ):
        reader = io.TextIOWrapper(f, encoding="utf-8")
        text = reader.read(1 << 20)
        pos = text.index("[") + 1
        while True:
            if len(text) - pos < 8192:
                text = text[pos:] + reader.read(1 << 20)
                pos = 0
            while text[pos] in " ,\t\r\n":
                pos += 1
            if text[pos] == "]":
                break
            try:
                record, pos = decoder.raw_decode(text, pos)
            except json.JSONDecodeError:
                more = reader.read(1 << 20)
                if not more:
                    raise
                text += more
                continue
            k = Path(record["name"]).stem
            if k in wanted:
                check(k not in items, "duplicate attributes")
                items[k] = record["attributes"]

    def norm(value):
        return "unknown" if value in ("undefined", "NA", "", None) else value

    return [dict(id=i, **{k: norm(items.get(i, {}).get(k)) for k in KEYS}) for i in ids]


def fresh():
    z = load(Q / (FRESH + "_inputs.npz"))
    ids = z["ids"]
    gt = ground(ids, "gp")
    out = []
    i = 0
    for key in sorted(verify(Q / "features" / (FRESH + ".done"))["sha256"]):
        p = load(R / key)
        n = len(p["ids"])
        np.testing.assert_array_equal(ids[i : i + n], p["ids"])
        g = gt[i : i + n]
        a = p["p_b0"]
        tp = count(g & a)
        out.append(np.column_stack([tp, count(a) - tp, count(g) - tp]))
        i += n
    check(i == len(ids), "rows")
    return ids, np.concatenate(out), attributes(ids)


def main():
    ranks = verify(Q / "rank.done")
    for case in CASES:
        for k in ("rank", "curve"):
            verify(Q / (case + "_" + k + ".done"))
    if (Q / "truth.done").exists():
        verify(Q / "truth.done")
        return
    verify(U / "truth.done")
    prior = load(U / "truth.npz")
    metadata = readrows(D / "val_meta.csv")
    part = readrows(U / "partition.csv")
    index = np.flatnonzero([v["role"] == "eval" for v in part])
    np.testing.assert_array_equal(prior["ids"], [v["id"] for v in metadata])
    started = time.time()
    check(started > ranks["unix"], "GT before scores")
    files = []
    for case in CASES:
        if case == "b0_fresh":
            ids, tags, meta = fresh()
        else:
            ids = prior["ids"][index]
            tags = prior[case.split("_")[0]][index]
            meta = [metadata[j] for j in index]
        np.testing.assert_array_equal(ids, load(Q / (case + "_scores.npz"))["ids"])
        np.testing.assert_array_equal(ids, [v["id"] for v in meta])
        dst = Q / (case + "_truth.npz")
        save(dst, ids=ids, t=tags, **{k: np.array([v[k] for v in meta]) for k in KEYS})
        files.append(dst)
        print(case, "labels", len(ids), flush=True)
    seal(
        Q / "truth.done",
        files + [Q / "rank.done"],
        unix=time.time(),
        fresh_gt_started=started,
        code=sha(Path(__file__)),
    )


if __name__ == "__main__":
    main()
