"""Same camera images and preprocessing at all three checkpoints, no held labels."""

from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from bddio import C, M, Pictures, check, read, save, seal, sha, verify
from common.bridge import load_target_model
from geometry_design import SUBSET
from geometry_extract import encoder
from predict import binary_features
from role_features import open_ds
from stage_plan import PANEL, STEPS, T


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    enc = encoder(True)
    nets = {}
    hashes = read(C / "trained.done")["sha256"]
    for s in STEPS:
        path = M / f"BDD-B0-s{s}.pt"
        check(sha(path) == hashes["02_baseline/" + path.name], "wrong model")
        meta = torch.load(path, map_location="cpu", weights_only=True)
        check(
            meta["step"] == s and meta["key"] == read(C / "trained.done")["key"],
            "checkpoint metadata",
        )
        nets[s] = load_target_model(path, "cuda", weights="model").model
    out = T / "features"
    version = sha(Path(__file__))
    for split in ("gp", PANEL):
        marker = out / f"{split}.done"
        if marker.exists():
            check(verify(marker)["code"] == version, "changed features")
            continue
        ds = Pictures(split)
        with open_ds(ds) as buf:
            ds.fp = buf
            loader = DataLoader(
                ds, batch_size=8, num_workers=2, pin_memory=True, prefetch_factor=2
            )
            items, waiting, offset = [], [], 0
            start = time.time()
            for b in loader:
                x = b.cuda(non_blocking=True).permute(0, 3, 1, 2).float().mul_(1 / 255)
                block = {}
                for s, net in nets.items():
                    dr, lane = net(x)
                    block[f"x{s}"] = binary_features(enc, x, dr, lane)[:, SUBSET]
                    m = (lane[:, :, 12:372].argmax(1) == 1).cpu().numpy()
                    block[f"p{s}"] = np.packbits(m.reshape(len(m), -1), axis=1)
                waiting.append(block)
                if len(waiting) == 64 or offset + len(waiting) * 8 >= len(ds):
                    data = {k: np.concatenate([v[k] for v in waiting]) for k in block}
                    end = offset + len(data["p5000"])
                    check(all(np.isfinite(v).all() for v in data.values()), "nan")
                    part = out / f"{split}_{offset:05d}.npz"
                    save(part, ids=ds.ids[offset:end], **data)
                    items.append(part)
                    print(split, end, round(time.time() - start, 1), flush=True)
                    waiting = []
                    offset = end
            check(offset == len(ds), "missing rows")
        del ds, buf, loader
        seal(marker, items, code=version, weights=sha(C / "trained.done"), rows=offset)


if __name__ == "__main__":
    main()
