"""Optional confidence-independent shape measurements from the original packed masks."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from archive import check, read, sha
from sources import EVAL, FOUR, setup

from quality_estimation.spatial_features import SpatialProfile

ROI = SpatialProfile.load().native[::2, ::2]
NEAR = np.isin(ROI[210:], [6, 7])
ROAD = np.isin(ROI[169:], [4, 5, 6, 7])
COLUMNS = (
    "road_near",
    "road_far",
    "horizon",
    "hood",
    "upper",
    "side",
    "progress",
    "fragment",
    "floating",
    "largest",
    "islands",
    "traces",
    "rows",
    "jumps",
    "pieces",
    "single",
    "width75",
)


def mask_stats(packed):
    lane = np.unpackbits(packed, axis=1)
    n = lane[210:] * NEAR
    count = n.sum()
    road = lane[169:] * ROAD
    # 30 m horizontal-plane projection is around row 182 in this camera.
    # These are fixed pixel bands, without depth or any validity mask.
    small = road[13:41].sum()
    horizon = road[:13].sum()
    hood = (lane[290:] * (ROI[290:] == 8)).sum()
    high = lane[:169].sum()
    edge = n[:, :48].sum() + n[:, -48:].sum()
    q = road[13:]
    _, _, st, _ = cv2.connectedComponentsWithStats(q, connectivity=8)
    pixels = st[1:, cv2.CC_STAT_AREA]
    height = st[1:, cv2.CC_STAT_HEIGHT]
    total = pixels.sum() + 16.0
    row = n.sum(1, dtype=np.int32)
    active = row > 0
    runs = n[:, 0].sum() + np.sum(n[:, 1:] > n[:, :-1])
    occupied = max(int(active.sum()), 1)
    return (
        np.log1p(count / 80),
        np.log1p(small / 50),
        np.log1p(horizon / 25),
        np.log1p(hood / 30),
        np.log1p(high / 80),
        np.log1p(edge / 50),
        height.max(initial=0) / 178.0,
        pixels[pixels < 50].sum() / total,
        pixels[height < 8].sum() / total,
        pixels.max(initial=0) / total,
        np.log1p(np.sum(pixels < 50)),
        np.log1p(np.sum(pixels >= 50)),
        active.mean(),
        np.log1p(10 * np.abs(np.diff(row)).sum() / (count + 16)),
        runs / occupied,
        count / (runs + 1),
        np.partition(row, 112)[112] / 30.0,
    )


def shape_file(source, work, m, role):
    folder = work / "features" / f"{m}-{role}"
    output = work / f"geometry-{m}-{role}.npz"
    info = read(folder / "complete.json")
    check(info["n"] == source.count(m, role) and info["model"] == source.verify(m)["parent"], m)
    if output.exists():
        return
    values = []
    with ThreadPoolExecutor(3) as pool:
        for off in range(0, info["n"], 128):
            x = folder / f"{off:05}.npz" if role == "GP_cal" else source.prediction(m, role, off)
            with np.load(x) as z:
                check(str(z["parent"]) == info["model"], x)
                values.extend(pool.map(mask_stats, z["pred"]))
    result = np.array(values)
    check(result.shape == (info["n"], len(COLUMNS)) and np.isfinite(result).all(), role)
    with output.open("xb") as f:
        np.savez(f, names=COLUMNS, values=result, receipt=sha(folder / "complete.json"))
    print(m, role, *result.shape, flush=True)


def load_geometry(work, m, role):
    receipt = work / "features" / f"{m}-{role}" / "complete.json"
    with np.load(work / f"geometry-{m}-{role}.npz") as z:
        check(str(z["receipt"]) == sha(receipt) and z["names"].tolist() == list(COLUMNS), role)
        return z["values"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("dev", "eval", "all"), default="all")
    parser.add_argument("--model", choices=FOUR)
    source, work, args = setup(parser)
    cv2.setNumThreads(1)
    for parent, role in EVAL.items():
        if args.model and parent != args.model:
            continue
        if (parent != "GP3" and args.stage != "eval") or (parent == "GP3" and args.stage != "dev"):
            for r in ("GP_fit", "GP_cal"):
                shape_file(source, work, parent, r)
        if args.stage != "dev":
            shape_file(source, work, parent, role)
