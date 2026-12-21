"""Descriptive audit of the two supervised splits. Never alter GT or predictions."""

import io
import os
import time
import zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from bddio import R, D, read, readrows, rows, write, check, digest, seal, verify
from medium_plan import U

A = R / "24_report"
DESIGN = dict(
    scope="After inspecting shifts in GT area. Descriptive only. Fixed train GP pool of 5000 and validation 10000. No new ranking, altered labels, filtering of candidate images or fitting.",
    measurement="Count positive pixels and contiguous horizontal foreground segments in a binary mask. Report median pixels per segment within each nonempty picture, then median across pictures. Horizontal spans depend on orientation and scene content and cannot establish physical width or an annotation defect.",
    layers="Original PNG > 1 at 1280x720; author linear 640x360 then > 1; original public Medium binary output. Entire image and three equal-height strips of the lower half. No image-space interpretation as metres.",
    checks="Verify resized GT support, public detector support and exact TP/FP/FN per ID versus the source and validation tables.",
)


def stats(m):
    # Include both borders even when an annotated line meets the image edge.
    lo = np.flatnonzero(m & ~np.pad(m[:, :-1], ((0, 0), (1, 0))))
    hi = np.flatnonzero(m & ~np.pad(m[:, 1:], ((0, 0), (0, 1))))
    check(len(lo) == len(hi), "unpaired runs")
    widths = hi - lo + 1
    check((widths > 0).all() and widths.sum() == m.sum(), "run accounting")
    edges = np.arange(3, 7) * m.shape[0] // 6
    out = dict(
        pixels=int(widths.sum()),
        spans=len(widths),
        median_span=np.median(widths) if len(widths) else np.nan,
    )
    y = lo // m.shape[1]
    for idx, (start, stop) in enumerate(zip(edges, edges[1:])):
        x = widths[(y >= start) & (y < stop)]
        out[f"band{idx + 1}"] = np.median(x) if len(x) else np.nan
    return out


def one(image, raw, mask, truth):
    native = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    check(native.shape == (720, 1280), "native geometry")
    valid = cv2.resize(native, (640, 360), interpolation=cv2.INTER_LINEAR) > 1
    pred = np.unpackbits(mask).reshape(360, 640).astype(bool)
    hit = np.count_nonzero(valid & pred)
    check((hit, pred.sum() - hit, valid.sum() - hit) == truth, image)
    return [
        (image, name, stats(m))
        for name, m in [
            ("native_gt", native > 1),
            ("linear_gt", valid),
            ("public_pred", pred),
        ]
    ]


def main():
    marker = A / "mask_support.done"
    if marker.exists():
        verify(marker)
        return
    plan = A / "mask_support_plan.json"
    if not plan.exists():
        write(plan, DESIGN)
    check(read(plan) == DESIGN, "audit design")
    blob = (Path(os.environ["DATA"]) / "archives/ll_seg_annotations.zip").read_bytes()
    check(
        digest(blob) == read(D / "sources.json")["ll_seg_annotations"]["sha256"],
        "label archive changed",
    )
    raw_table = []
    agg = []
    paths = []
    with zipfile.ZipFile(io.BytesIO(blob)) as archive, ThreadPoolExecutor(3) as pool:
        for split, source in [
            ("gp", R / "26_source" / "source.npz"),
            ("val", R / "22_spatial" / "val.npz"),
        ]:
            control = U / "features" / (split + ".done")
            files = sorted(verify(control)["sha256"])
            paths.extend([source, control])
            with np.load(source, allow_pickle=False) as t:
                ids = t["ids"]
                counts = np.column_stack([t[f"public_{k}"] for k in ("tp", "fp", "fn")])
            np.testing.assert_array_equal(
                ids, [r["id"] for r in readrows(D / (split + ".csv"))]
            )
            sub = "train" if split == "gp" else "val"
            pos = 0
            for f in files:
                with np.load(R / f, allow_pickle=False) as chunk:
                    names = chunk["ids"]
                    masks = chunk["p_public"]
                np.testing.assert_array_equal(names, ids[pos : pos + len(names)])
                tasks = [
                    pool.submit(
                        one,
                        img,
                        archive.read(f"bdd_lane_gt/{sub}/{img}.png"),
                        mask,
                        tuple(counts[pos + i]),
                    )
                    for i, (img, mask) in enumerate(zip(names, masks))
                ]
                for task in tasks:
                    for item, kind, info in task.result():
                        raw_table.append(dict(split=split, id=item, kind=kind, **info))
                pos += len(names)
                print(split, pos, time.strftime("%H:%M:%S"), flush=True)
            check(pos == len(ids), "missing observations")
            for kind in ("native_gt", "linear_gt", "public_pred"):
                vals = [
                    r for r in raw_table if r["split"] == split and r["kind"] == kind
                ]
                made = dict(
                    split=split,
                    kind=kind,
                    n=len(vals),
                    nonempty=sum(r["pixels"] > 0 for r in vals),
                )
                for key in (
                    "pixels",
                    "spans",
                    "median_span",
                    "band1",
                    "band2",
                    "band3",
                ):
                    x = np.asarray([v[key] for v in vals])
                    made[key] = np.nanmedian(x)
                    if key.startswith("band"):
                        made[key + "_n"] = np.isfinite(x).sum()
                agg.append(made)
    details = A / "mask_support_photos.csv"
    tab = A / "mask_support.csv"
    rows(details, raw_table)
    rows(tab, agg)
    seal(
        marker,
        [plan, *paths, details, tab],
        unix=time.time(),
        matches=len(raw_table) // 3,
    )


if __name__ == "__main__":
    main()
