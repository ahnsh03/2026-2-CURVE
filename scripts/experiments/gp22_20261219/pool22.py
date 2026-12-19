"""Build a disjoint GP_fit reserve. No candidate images, annotations or selection lists."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from archive import REPO, check, read, sha
from dataset import archived_labels, csv_out, measure_frame, raw_features, save_json
from designs import columns, expand, matrix
from iou_cv import BASE, cli
from single20 import SPEC as BASE20
from sources import FOUR
from study import targets

from quality_estimation.spatial_features import SpatialProfile

SPEC = BASE20 + " NF"
COLS = list(expand(SPEC))
CONFIG = REPO / "config/curve_offline_gp.json"


def config():
    cfg = read(CONFIG)
    check(cfg["columns"] == COLS and len(COLS) == 22 and cfg["gp"] == BASE, CONFIG)
    return cfg


def x22(d, names):
    return matrix(columns(d, names), SPEC)


def load22(path):
    with np.load(path, allow_pickle=False) as z:
        check(z["columns"].tolist() == COLS, path)
        return {
            k: z[k] for k in ("x", "y", "ids", "kind", "valid", "member", "road", "session", "period")
        }


def summarize(m, d):
    rows = []
    for name in ("member", "reserve", "dark", "haze", "blur"):
        mask = d["member"] if name == "member" else (~d["member"]) & (d["kind"] == name)
        y = d["y"][mask & d["valid"], 0]
        rows.append(
            dict(
                parent=m,
                source=name,
                n=mask.sum(),
                valid=len(y),
                zero=(y == 0).sum(),
                under25=(y < 0.25).sum(),
                under50=(y < 0.50).sum(),
                mean=y.mean(),
            )
        )
    return rows


def prepare(source, work, args, m):
    dst = args.out / f"pool-{m}.npz"
    GP = "GP_fit"
    n = source.count(m, GP)
    rec = source.verify(m)
    check(n == 2432, m)
    root = source.root(m) / "selectors" / m
    ids = read(root / "membership.json")[GP]["ids"]
    digest = sha(Path(__file__).with_name("extra_features.py"))
    rows = source.rows(GP)
    check(len(rows) == 5955, GP)
    d, names = raw_features(source, work, m, GP)
    arr = x22(d, names)
    y0, v0, _ = archived_labels(source, m, GP, n)
    pieces = defaultdict(list)

    def add(x, y, v, ix, kind):
        for key, val in dict(x=x, y=y, valid=v, ix=ix, kind=kind).items():
            pieces[key].append(val)

    add(arr, y0, v0, np.arange(n), np.full(n, "reserve"))
    regs = SpatialProfile.load().native[::2, ::2]
    receipt = {}
    with ThreadPoolExecutor(4) as pool:
        for off in [0, *range(n, len(rows), 128)]:
            f = args.out / "gpu" / f"{m}-{off:05}.npz"
            key = f"{off:05}"
            gt = source.bank / "cache" / GP / key
            info = read(gt.with_suffix(".json"))
            ix = np.arange(off, min(off + 128, len(rows)))
            check(
                info["ids"] == [rows[i]["id"] for i in ix]
                and info["range_m"] == 30
                and info["protocol"] == source.digest
                and info["source"] == source.protocol["roles"][GP]["sha256"],
                f,
            )
            truth = np.load(gt.with_suffix(".y.npy"))
            check(len(truth) == len(ix), gt)
            receipt[f.name] = sha(f)
            with np.load(f) as z:
                check(
                    z["ids"].tolist() == info["ids"]
                    and str(z["parent"]) == rec["parent"]
                    and str(z["source"]) == digest,
                    f,
                )
                for tag in ["native", "stress"] if off else ["native"]:
                    stats = pool.map(
                        lambda pair: measure_frame(pair, regs),
                        zip(truth, z[tag + "_mask"], strict=True),
                    )
                    values = dict(
                        zip(("raw", "visible", "counts"), map(np.stack, zip(*stats)), strict=True)
                    )
                    y, v, _ = targets(values)
                    check(z[tag].shape == (len(ix), 22) and np.isfinite(z[tag]).all(), f)
                    if not off:
                        np.testing.assert_allclose(z[tag], arr[ix], atol=1e-7, rtol=1e-6)
                        np.testing.assert_array_equal(y, y0[ix])
                        np.testing.assert_array_equal(v, v0[ix])
                        with np.load(source.prediction(m, GP, 0)) as ref:
                            np.testing.assert_array_equal(z["native_mask"], ref["pred"])
                    else:
                        kind = z["types"] if tag == "stress" else np.full(len(ix), "reserve")
                        add(z[tag], y, v, ix, kind)
    data = {k: np.concatenate(vals) for k, vals in pieces.items()}
    idx = data.pop("ix")
    for k in ("session", "road", "id"):
        data["ids" if k == "id" else k] = np.asarray([rows[i][k] for i in idx])
    h = np.asarray([int(rows[i]["hour"]) for i in idx])
    data["period"] = np.select(
        [(h >= 8) & (h <= 15), (h <= 4) | (h >= 19)], ["day", "night"], default="transition"
    )
    data["member"] = np.isin(data["ids"], ids)
    member = np.flatnonzero(data["member"])
    check(len(member) == 1400 and data["valid"][member].all() and np.all(member < n), m)
    lookup = {data["ids"][j]: j for j in member}
    order = np.r_[[lookup[i] for i in ids], np.flatnonzero(~data["member"])]
    data = {k: v[order] for k, v in data.items()}
    check(len(set(zip(data["ids"], data["kind"]))) == len(idx), m)
    with dst.open("xb") as out:
        np.savez(out, **data, columns=COLS, parent=rec["parent"])
    save_json(
        args.out / f"inputs-{m}.json",
        dict(
            sha256=sha(dst),
            source=digest,
            shards=receipt,
            parent=rec["parent"],
            protocol=source.digest,
            membership=sha(root / "membership.json"),
        ),
    )
    print(m, summarize(m, data), flush=True)
    return summarize(m, data)


def build(source, work, args):
    config()
    cv2.setNumThreads(1)
    report = []
    for m in FOUR:
        report.extend(prepare(source, work, args, m))
    csv_out(args.report / "pool.csv", report)


if __name__ == "__main__":
    build(*cli(__doc__))
