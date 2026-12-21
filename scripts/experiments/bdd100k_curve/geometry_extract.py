"""Recompute image-only measurements once for the three geometry assumptions."""

import dataclasses

import numpy as np
import torch
from bddio import C, F, M, Pictures, check, save, seal, sha, verify
from geometry_design import BRANCHES, SUBSET
from predict import PROFILE, binary_features
from torch.utils.data import DataLoader

from common.bridge import load_target_model
from quality_estimation.gp22_features import GP22Features


def reassign(mask, global_scope=False):
    a = mask.copy()
    if global_scope:
        a[:] = 6
    else:
        w = a.shape[1]
        a[a == 8] = np.broadcast_to(np.where(np.arange(w) < w // 2, 6, 7), a.shape)[
            a == 8
        ]
    return a


def encoder(whole):
    p = dataclasses.replace(
        PROFILE,
        native=reassign(PROFILE.native, whole),
        small=reassign(PROFILE.small, whole),
    )
    item = GP22Features(p, "cuda")
    if whole:
        # All pixels go to one common measurement. The discarded F column is not used.
        item.zones[1] = item.zones[0]
    return item


@torch.inference_mode()
def run(grid=False):
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cp = M / "BDD-B0-s15000.pt"
    key = verify(C / "trained.done")["model_sha"]
    check(key == sha(cp), "wrong baseline")
    net = load_target_model(cp, "cuda", weights="model").model
    enc = (
        [encoder(True)]
        if grid
        else [GP22Features(PROFILE, "cuda"), encoder(False), encoder(True)]
    )
    prefix = "grid_" if grid else "geometry_"
    held = "gridtest" if grid else "holdout"
    keys = ["global11", "local", "entropy"] if grid else BRANCHES
    for split in (held, "gp", "val"):
        done = C / (prefix + split + ".done")
        if done.exists():
            verify(done)
            continue
        ds = Pictures(split)
        root = F / (prefix + split)
        root.mkdir(exist_ok=True)
        loader = DataLoader(
            ds, batch_size=8, num_workers=2, pin_memory=True, prefetch_factor=2
        )
        buf = []
        offset = 0
        parts = []
        drift = 0.0
        for batch in loader:
            x = batch.cuda(non_blocking=True).permute(0, 3, 1, 2).float().mul_(1 / 255)
            dr, lane = net(x)
            m = (lane[:, :, 12:372].argmax(1) == 1).cpu().numpy()
            xs = [binary_features(a, x, dr, lane) for a in enc]
            xs[-1] = xs[-1][:, SUBSET]
            if grid:
                from grid_local import local_features

                xs.extend(local_features(x, dr, lane))
            buf.append(
                dict(zip(keys, xs), masks=np.packbits(m.reshape(len(x), -1), axis=1))
            )
            if len(buf) == 64 or offset + len(buf) * 8 >= len(ds):
                data = {k: np.concatenate([v[k] for v in buf]) for k in buf[0]}
                end = offset + len(data["masks"])
                part = root / f"{offset:05d}.npz"
                check(
                    all(np.isfinite(v).all() for v in data.values()),
                    "missing measurement",
                )
                if split != held:
                    with np.load(F / split / part.name) as t:
                        np.testing.assert_array_equal(t["ids"], ds.ids[offset:end])
                        np.testing.assert_array_equal(t["masks"], data["masks"])
                        if grid:
                            np.testing.assert_allclose(
                                t["entropy"], data["entropy"], atol=1e-7
                            )
                            with np.load(F / ("geometry_" + split) / part.name) as base:
                                d = float(
                                    np.max(np.abs(base["global11"] - data["global11"]))
                                )
                        else:
                            d = float(np.max(np.abs(t["x"] - data["fixed20"])))
                        drift = max(drift, d)
                        check(d < 1e-6, "fixed features do not reproduce")
                keep = {"masks": data["masks"]} if split == held else {}
                save(
                    part,
                    ids=ds.ids[offset:end],
                    model_sha=key,
                    **{k: data[k] for k in keys},
                    **keep,
                )
                parts.append(part)
                buf = []
                offset = end
                print(split, offset, "max drift", drift, flush=True)
        check(len(ds) == offset, "missing images")
        seal(
            done,
            parts,
            model=key,
            drift=drift,
            count=offset,
            design=sha(C / (prefix + "plan.done")),
        )


if __name__ == "__main__":
    import sys

    run("--grid" in sys.argv)
