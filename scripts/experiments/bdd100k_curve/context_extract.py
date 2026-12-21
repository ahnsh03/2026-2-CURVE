"""One blind GPU pass with a read-only encoder hook. Do not mount any annotations."""

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from bddio import R, check, digest, save, seal, sha, verify
from medium_plan import HASHES
from review_extract import Dataset, network
from review_plan import FRESH
from torch.utils.data import DataLoader

J = R / "17_context"


def pool(feature, dr, lane):
    check(feature.shape[1:] == (64, 48, 80), "unexpected encoder output")
    fmap = feature[:, :, 2:-2]
    weights = torch.stack([z.softmax(1)[:, 1] for z in (dr, lane)], 1)
    weights = F.avg_pool2d(weights, 8, 8)[:, :, 2:-2].flatten(2)

    def weighted(w):
        return torch.bmm(fmap.flatten(2), w[:, :, None]).squeeze(-1) / w.sum(
            1, keepdim=True
        ).clamp_min(1e-6)

    cols = torch.cat(
        [
            fmap.mean((2, 3)),
            fmap.std((2, 3), unbiased=False),
            weighted(weights[:, 0]),
            weighted(weights[:, 1]),
        ],
        1,
    )
    return cols.cpu().numpy()


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    nets = {m: network(m) for m in HASHES}
    feature = {}

    def capture(module, inputs, out):
        feature["x"] = out[0].clone()

    handles = [net.encoder.register_forward_hook(capture) for net in nets.values()]
    root = J / "features"
    for split in ("gp", "val", FRESH):
        out = root / (split + ".npz")
        marker = root / (split + ".done")
        if marker.exists():
            check(verify(marker)["code"] == sha(Path(__file__)), "source changed")
            continue
        loader_ds = Dataset(split)
        loader = DataLoader(
            loader_ds,
            batch_size=16,
            shuffle=False,
            num_workers=2,
            prefetch_factor=2,
            pin_memory=True,
        )
        models = ["b0", "public"] if split == "val" else ["b0"]
        cols = {m: [] for m in models}
        hashes = {m: [] for m in models}
        start = time.time()
        for step, b in enumerate(loader, 1):
            x = (
                b.permute(0, 3, 1, 2).contiguous().cuda(non_blocking=True).float()
                / 255.0
            )
            for m in models:
                dr, lane = nets[m](x)
                v = pool(feature.pop("x"), dr, lane)
                cols[m].append(v)
                p = (lane.argmax(1)[:, 12:-12] == 1).cpu().numpy()
                hashes[m].extend(
                    digest(a.tobytes())
                    for a in np.packbits(p.reshape(len(b), -1), axis=1)
                )
            if step % 128 == 0:
                print(split, step * 16, round(time.time() - start, 1), flush=True)
        values = {}
        for m in models:
            v = np.concatenate(cols[m])
            check(
                v.shape == (len(loader_ds), 256) and np.isfinite(v).all(),
                "invalid context",
            )
            values[m] = v
            values[m + "_sha"] = np.array(hashes[m], dtype="S64")
        save(out, ids=loader_ds.ids, **values)
        seal(
            marker,
            [out],
            code=sha(Path(__file__)),
            seconds=time.time() - start,
            weights=HASHES,
            rows=len(loader_ds),
        )
        print(split, len(loader_ds), "done", flush=True)
        loader_ds.fp.close()
    for h in handles:
        h.remove()


if __name__ == "__main__":
    main()
