"""Recompute the two binary head planes from frozen RGB input shards, without GT."""

import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from archive import Archive, PARENTS, check
from quality_estimation.roi10 import reduce_heads
from quality_estimation.spatial_features import SpatialProfile

GEOMETRY = SimpleNamespace(
    original_hw=(720, 1280), target_hw=(384, 640), resized_hw=(360, 640), pad_ltrb=(0, 12, 0, 12)
)


def masks(profile):
    left, right = [(profile.small == profile.region_names.index("near_" + s)) for s in ("left", "right")]
    far = np.isin(profile.small, [profile.region_names.index("far_" + s) for s in ("left", "right")])
    return left, right, left | right, far


def summaries(maps, regions):
    """Match the float32 reduction order of _output_values, including zero lane mass."""
    if maps.dtype != np.uint8 or maps.shape != (2, 180, 320):
        raise ValueError("expected uint8 drive and lane planes")
    drive, lane = maps.astype(np.float32) / 255.0
    left, right, near, far = regions
    return np.array(
        [
            drive[left].mean(),
            drive[right].mean(),
            (lane[near] * (1 - drive[near])).mean(),
            (lane[far] * (1 - drive[far])).mean(),
        ],
        dtype=np.float32,
    )


def infer(net, rgb, validate):
    import torch

    # Match cycle.forward, including batch size, channels-last strides and softmax argmax.
    maps = []
    for j in range(0, len(rgb), 8):
        x = torch.from_numpy(rgb[j : j + 8]).cuda().permute(0, 3, 1, 2).float().mul_(1 / 255)
        d, m = net(x)
        p = m.float().softmax(1)
        cls = p.argmax(1)
        drive = d.argmax(1)
        planes = torch.stack((drive == 1, (cls == 1) | (cls == 2)), 1)[:, :, 12:372]
        # All pooled values are exact multiples of 1/4. Round ties to even as in np.rint.
        pooled = torch.nn.functional.avg_pool2d(planes.float(), 2)
        binary = (pooled * 255.0).round().byte().cpu().numpy()
        if validate and j == 0:
            original = reduce_heads(drive[0].cpu().numpy(), p[0].cpu().numpy(), GEOMETRY)
            np.testing.assert_array_equal(binary[0], original[:2])
        maps.append(binary)
    return np.concatenate(maps)


def extract(archive, folder, parent, role, n, digest, net, regions):
    import torch
    from archive import read

    source = archive.protocol["roles"][role]["sha256"]
    cache = archive.old / "cache" / role
    check(read(cache / "complete.json")["source"] == source, cache)
    dst = folder / f"{parent}-{role}.npz"
    if dst.exists():
        with np.load(dst) as z:
            check(str(z["parent"]) == digest and str(z["source"]) == source and len(z["nf"]) == n, dst)
        return
    start = perf_counter()
    rates = []
    feature_time = forward_time = 0.0
    for offset in range(0, n, 128):
        rgb = np.load(cache / f"{offset:05}.x.npy")
        path = archive.prediction(parent, role, offset)
        with np.load(path) as z:
            check(str(z["parent"]) == digest and len(rgb) == int(z["n"]), path)
            expected = z["x"][:, [10, 15, 27]]
        t = perf_counter()
        planes = infer(net, rgb, offset == 0)
        t2 = perf_counter()
        s = np.stack([summaries(pair, regions) for pair in planes])
        feature_time += perf_counter() - t2
        forward_time += t2 - t
        actual = np.column_stack((s[:, :2], s[:, 2] - s[:, 3]))
        np.testing.assert_array_equal(actual, expected, err_msg=str(path))
        rates.append(s[:, 2:])
        if offset % 2560 == 0:
            print(parent, role, offset + len(rgb), "exact", round(perf_counter() - start, 2), flush=True)
    wall = perf_counter() - start
    with dst.open("xb") as stream:
        np.savez(
            stream,
            nf=np.concatenate(rates)[:n],
            source=source,
            parent=digest,
            forward_s=forward_time,
            summary_s=feature_time,
            wall_s=wall,
            tf32=torch.backends.cudnn.allow_tf32,
            deterministic=torch.backends.cudnn.deterministic,
        )
    print(dst.name, n, "seconds", wall, flush=True)


def main():
    import torch
    from common.bridge import load_target_model

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("runs", "outputs", "maps"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    args.maps.mkdir(exist_ok=True, parents=True)
    archive = Archive(args.runs, args.outputs)
    regions = masks(SpatialProfile.load())
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.__version__, torch.cuda.get_device_name(), np.__version__)
    with torch.inference_mode():
        for parent in PARENTS:
            rec = archive.verify(parent)
            # Original B0 ran before training. Later parents ran after train_new.run.
            torch.backends.cudnn.deterministic = parent != "B0"
            torch.backends.cudnn.allow_tf32 = parent == "B0"
            model = load_target_model(
                archive.bank / "models" / parent / "checkpoint.pt", "cuda", weights="model"
            ).model.eval()
            for role, n in archive.roles(parent):
                extract(archive, args.maps, parent, role, n, rec["parent"], model, regions)


if __name__ == "__main__":
    main()
