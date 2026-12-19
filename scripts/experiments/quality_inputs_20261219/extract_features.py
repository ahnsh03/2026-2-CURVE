"""Frozen-model extraction. This process never opens a GT array."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import cv2
import numpy as np
import torch
from archive import PRIMARY, check, read, sha
from extract import GEOMETRY, masks, summaries
from measurements import VIEWS, aligned, measure, regions
from sources import EVAL, FOUR, PARENTS, setup

from common.bridge import load_target_model
from quality_estimation.compact_environment import RAW_COLUMNS
from quality_estimation.roi10 import reduce_heads
from quality_estimation.selected_region_features import extract_selected_features
from quality_estimation.spatial_features import SpatialProfile

PROFILE = SpatialProfile.load()
COL = read(PRIMARY / "bundle_manifest.json")["ordered_features"]
STATIC = list(dict.fromkeys(COL[:10] + list(RAW_COLUMNS)))
DUMMY = np.zeros((720, 1280, 3), np.uint8)
MASKS = masks(PROFILE)


def dynamic(pair):
    d, p = pair
    maps = reduce_heads(d, p, GEOMETRY)
    return extract_selected_features(DUMMY, maps, PROFILE, COL[10:], marking_probability=p)


def forward(model, batch, region, need_dynamic, executor):
    inputs = torch.from_numpy(batch).cuda().permute(0, 3, 1, 2).float().mul_(1 / 255)
    drive, marking = model(inputs)
    alt = ((v, aligned(model, inputs, v)) for v in VIEWS)
    features, names, lane = measure(inputs, marking, drive, region, alt)
    p = marking.float().softmax(1)
    cls = p.argmax(1)[:, 12:372]
    d = drive.argmax(1)
    binary = torch.stack((d[:, 12:372] == 1, (cls == 1) | (cls == 2)), 1)
    maps = (torch.nn.functional.avg_pool2d(binary.float(), 2) * 255.0).round().byte().cpu().numpy()
    stats = [summaries(a, MASKS) for a in maps]
    extra = []
    if need_dynamic:
        extra = list(executor.map(dynamic, zip(d.cpu().numpy(), p.cpu().numpy())))
    return features.cpu().numpy(), names, np.packbits(lane.cpu().numpy(), axis=-1), stats, extra


def shard(source, model, m, role, offset, rows, rec, dev, executor):
    ids = [r["id"] for r in rows]
    rgb = source.rgb(role, offset, ids)
    path = source.prediction(m, role, offset)
    missing = role == "GP_cal" and offset >= 2048
    if not missing:
        with np.load(path) as z:
            check(str(z["parent"]) == rec["parent"] and int(z["n"]) == len(ids), path)
            x, env, ref = z["x"], z["env"], z["pred"]
    else:
        s = np.load(source.old / "cache" / role / f"{offset:05}.s.npy")
        env = s[:, [STATIC.index(k) for k in RAW_COLUMNS]]
    packed, stats, extra, new = [], [], [], []
    t = perf_counter()
    for start in range(0, len(ids), 8):
        features, names, mask, nf, dyn = forward(model, rgb[start : start + 8], dev, missing, executor)
        packed.append(mask)
        stats.extend(nf)
        extra.extend(dyn)
        new.append(features)
    pred = np.concatenate(packed)
    stats = np.stack(stats)
    if missing:
        x = np.column_stack((s[:, :10], np.stack(extra)))
    else:
        np.testing.assert_array_equal(pred, ref, err_msg=str(path))
    np.testing.assert_array_equal(
        x[:, [10, 15, 27]], np.column_stack((stats[:, :2], stats[:, 2] - stats[:, 3])), err_msg=str(path)
    )
    result = dict(ids=np.array(ids), x=x, env=env, nf=stats[:, 2:], new=np.concatenate(new))
    if role == "GP_cal":
        result["pred"] = pred
    check(np.isfinite(result["new"]).all(), path)
    return result, names, perf_counter() - t


def extract(source, dest, model, m, role, rec, dev, executor):
    folder = dest / f"{m}-{role}"
    folder.mkdir(exist_ok=True)
    n = source.count(m, role)
    rows = source.rows(role)[:n]
    receipt = folder / "complete.json"
    if receipt.exists():
        previous = read(receipt)
        check(previous["model"] == rec["parent"] and previous["n"] == n, receipt)
        return
    files = {}
    t = perf_counter()
    forwards = 0.0
    for off in range(0, n, 128):
        path = folder / f"{off:05}.npz"
        if path.exists():
            with np.load(path) as z:
                check(str(z["parent"]) == rec["parent"], path)
                names = z["names"].tolist()
                forwards += float(z["seconds"])
        else:
            z, names, seconds = shard(
                source, model, m, role, off, rows[off : off + 128], rec, dev, executor
            )
            temp = path.with_suffix(".partial")
            with temp.open("wb") as stream:
                np.savez(stream, **z, names=names, parent=rec["parent"], seconds=seconds)
            temp.replace(path)
            forwards += seconds
        files[path.name] = sha(path)
        if off % 1280 == 0:
            print(
                m, role, min(off + 128, n), "/", n, "elapsed", round(perf_counter() - t, 1), flush=True
            )
    import json

    with receipt.open("x") as stream:
        json.dump(
            dict(
                model=rec["parent"],
                n=n,
                seconds=forwards,
                columns=len(names),
                deterministic=torch.backends.cudnn.deterministic,
                tf32=torch.backends.cudnn.allow_tf32,
                files=files,
            ),
            stream,
            indent=2,
        )
    print("done", m, role, round(forwards, 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("dev", "main", "extra", "all"), default="all")
    source, work, args = setup(parser)
    dest = work / "features"
    dest.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = regions(PROFILE, "cuda")
    print(torch.__version__, torch.cuda.get_device_name(), np.__version__, flush=True)
    sections = {
        "dev": [(m, ("GP_fit", "GP_cal")) for m in PARENTS],
        "main": [(m, (EVAL[m],)) for m in PARENTS],
        "extra": [(FOUR[-1], ("GP_fit", "GP_cal", "TN"))],
    }
    with torch.inference_mode(), ThreadPoolExecutor(5) as executor:
        for key, jobs in sections.items():
            if args.stage not in ("all", key):
                continue
            for m, roles in jobs:
                rec = source.verify(m)
                model = load_target_model(
                    source.root(m) / "models" / m / "checkpoint.pt", "cuda", weights="model"
                ).model.eval()
                for role in roles:
                    # Original process settings differ before/after the first training loop.
                    fast = m == "B0" or role == "TN"
                    torch.backends.cudnn.deterministic = not fast
                    torch.backends.cudnn.allow_tf32 = fast
                    extract(source, dest, model, m, role, rec, dev, executor)


if __name__ == "__main__":
    main()
