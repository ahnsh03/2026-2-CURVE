"""Verify a single-forward implementation against the locked wide run on untouched fit images."""

import argparse
from time import perf_counter

import numpy as np
import torch
from archive import REPO, check, read, sha
from dataset import csv_out
from designs import columns, expand, matrix
from measurements import regions
from single20 import SPEC, extract
from sources import FOUR, setup

from common.bridge import load_target_model
from quality_estimation.spatial_features import SpatialProfile


def timed(fn, rounds=64):
    for _ in range(6):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(rounds):
        start = perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(1000 * (perf_counter() - start))
    return np.percentile(times, [50, 95])


def benchmark(source, work):
    plan = read(REPO / "docs/experiments/quality-inputs-20261219/plan.json")
    cfg = plan["recipes"]["single"]
    check(cfg["spec"] == SPEC and list(expand(SPEC)) == cfg["columns"], SPEC)
    masks = regions(SpatialProfile.load(), "cuda")
    report = []
    for m in FOUR:
        rec = source.verify(m)
        torch.backends.cudnn.deterministic = m != "B0"
        torch.backends.cudnn.allow_tf32 = m == "B0"
        net = load_target_model(
            source.root(m) / "models" / m / "checkpoint.pt", "cuda", weights="model"
        ).model.eval()
        f = work / "features" / (m + "-GP_fit") / "00000.npz"
        check(sha(f) == read(f.with_name("complete.json"))["files"][f.name], m)
        with np.load(f) as z:
            x = source.rgb("GP_fit", 0, z["ids"].tolist())
            ref = matrix(columns(z, z["names"].tolist()), SPEC)
            check(str(z["parent"]) == rec["parent"], m)
        x = torch.from_numpy(x).to("cuda").permute(0, 3, 1, 2).float().mul_(1 / 255)
        pred = np.concatenate([extract(b, net(b)[1], masks) for b in x.split(8)])
        max_diff = np.max(abs(pred - ref))
        np.testing.assert_allclose(pred, ref, rtol=1e-6, atol=1e-7)
        for size in (1, 8):
            b = x[:size]
            marking = net(b)[1]
            t0 = timed(lambda: net(b))
            t1 = timed(lambda: extract(b, marking, masks))
            t2 = timed(lambda: extract(b, net(b)[1], masks))
            row = dict(
                model=m,
                frames=len(x),
                batch=size,
                max_abs=max_diff,
                gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),
                tf32=torch.backends.cudnn.allow_tf32,
            )
            for k, t in zip(("net", "features", "combined"), (t0, t1, t2)):
                row[k + "_p50_ms"] = float(t[0])
                row[k + "_p95_ms"] = float(t[1])
            report.append(row)
            print(row, flush=True)
    csv_out(work / "features/benchmark.csv", report)


if __name__ == "__main__":
    source, work, args = setup(argparse.ArgumentParser(description=__doc__))
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        benchmark(source, work)
