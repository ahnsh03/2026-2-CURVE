"""Extract exactly seven scalars from binary lane logits. No ROI or drive result needed."""

from pathlib import Path
import time
import numpy as np
import torch
from bddio import R, check, save, seal, sha, verify
from medium_plan import HASHES
from review_extract import Dataset, network

ROOT = R / "29_single" / "features"


def summaries(logits):
    z = logits[:, :, 12:-12]
    p = z.softmax(1)[:, 1]
    m = z.argmax(1) == 1
    pos = m.float().sum((1, 2))
    inside = (m * p).sum((1, 2))
    outside = (~m * p).sum((1, 2))
    entropy = -(torch.special.xlogy(p, p) + torch.special.xlogy(1 - p, 1 - p))
    x = torch.stack(
        (
            torch.log1p(pos / 80),
            inside / (pos + outside + 16),
            m.any((1, 2)).float(),
            torch.log1p(p.sum((1, 2)) / 80),
            p.amax((1, 2)),
            torch.log1p(((p > 0.2) & (p < 0.8)).sum((1, 2)).float() / 80),
            entropy.mean((1, 2)),
        ),
        dim=1,
    )
    return x, m


def extract(ds, net, name, batch):
    stage = f"{name}_{batch}"
    marker = ROOT / (stage + ".done")
    code = sha(Path(__file__))
    if marker.exists():
        check(verify(marker)["code"] == code, "extraction drift")
        return
    size = len(ds)
    check(size == 10000, "unexpected dataset")
    files = []
    start = time.perf_counter()
    for j in range(0, size, 512):
        stop = min(j + 512, size)
        file = ROOT / f"{stage}_{j:05d}.npz"
        done = file.with_suffix(".done")
        files.append(file)
        if done.exists():
            check(verify(done)["code"] == code, "source drift")
            continue
        features, mask = [], []
        latency = []
        # The preceding file only provides inputs. One net call per chosen batch.
        loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(ds, range(j, stop)),
            batch_size=batch,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
        )
        for rgb in loader:
            before = time.perf_counter()
            x = rgb.permute(0, 3, 1, 2).contiguous().cuda().float() / 255.0
            _, logits = net(x)
            f, m = summaries(logits)
            features.append(f.cpu().numpy())
            mask.append(np.packbits(m.cpu().numpy().reshape(len(x), -1), axis=1))
            latency.append((time.perf_counter() - before) * 1000)
        a = np.concatenate(features)
        check(a.shape == (stop - j, 7) and np.isfinite(a).all(), "bad feature table")
        save(
            file, ids=ds.ids[j:stop], x=a, packed=np.concatenate(mask), ms=np.array(latency)
        )
        seal(done, [file], code=code, weight=HASHES[name], unix=time.time())
        print(stage, stop, round(time.perf_counter() - start, 1), flush=True)
    seal(
        marker,
        files,
        code=code,
        weight=HASHES[name],
        unix=time.time(),
        gpu=torch.cuda.get_device_name(),
    )


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ds = Dataset("val")
    for m in ("public", "b0"):
        net = network(m)
        for batch in (16, 1):
            extract(ds, net, m, batch)
        del net
    ds.fp.close()


if __name__ == "__main__":
    main()
