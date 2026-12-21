"""Generate GT-free observations from originals and three controlled perturbations."""

import io
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from bddio import D, Pictures, check, readrows, save, seal, sha, verify
from geometry_design import SUBSET
from geometry_extract import encoder
from medium_plan import HASHES, SPEC, WEIGHTS
from predict import binary_features
from review_plan import FRESH, Q
from torch.utils.data import DataLoader

from twinlite_morai import load_external_twinlite


class Dataset(Pictures):
    def __init__(self, split):
        folder = Q if split == FRESH else D
        self.entries = readrows(folder / (split + ".csv"))
        self.ids = np.array([r["id"] for r in self.entries])
        self.fp = io.BytesIO((folder / (split + ".jpgs")).read_bytes())


def views(net, x, p, m):
    iou, delta, peak, area = [], [], [], []
    for gamma in (None, 0.7, 1.4):
        if gamma is None:
            y = x.flip(3)
        else:
            y = x.clone()
            y[:, :, 12:-12] = y[:, :, 12:-12].pow(gamma)
        logits = net(y)[1][:, :, 12:-12]
        if gamma is None:
            logits = logits.flip(3)
        prob = logits.softmax(1)[:, 1]
        alt = logits.argmax(1) == 1
        union = (alt | m).sum((1, 2))
        iou.append(torch.where(union > 0, (alt & m).sum((1, 2)) / union, 1.0))
        delta.append(
            (prob - p).abs().sum((1, 2)) / (p + prob).sum((1, 2)).clamp_min(1.0)
        )
        peak.append(prob.amax((1, 2)))
        area.append(alt.sum((1, 2)).float())
    areas = torch.stack(area)
    return [
        iou[0],
        torch.minimum(iou[1], iou[2]),
        torch.stack(delta).mean(0),
        torch.stack(peak).amax(0),
        torch.log1p(areas.mean(0) / 80),
        (areas > 0).float().mean(0),
    ]


def extra(net, x, drive, lane):
    dr = drive[:, :, 12:-12].argmax(1) == 1
    lane_logits = lane[:, :, 12:-12]
    p = lane_logits.softmax(1)[:, 1]
    m = lane_logits.argmax(1) == 1
    rgb = x[:, :, 12:-12]
    g = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    bg = F.avg_pool2d(g[:, None], 13, stride=1, padding=6, count_include_pad=False)[
        :, 0
    ]
    c = (g - bg) / (0.05 + g + bg)
    high, low = rgb.amax(1), rgb.amin(1)
    paint = ((high - low) < (0.4 * high + 0.02)) | (
        (rgb[:, 0] > rgb[:, 2]) & (rgb[:, 1] > rgb[:, 2] * 1.25)
    )
    road_paint = (c > 0.08) & (g - bg > 0.025) & paint & dr
    entropy = -(torch.special.xlogy(p, p) + torch.special.xlogy(1 - p, 1 - p))
    d = (1, 2)
    single = [
        m.any(d).float(),
        torch.log1p(p.sum(d) / 80),
        p.amax(d),
        torch.log1p(((p > 0.2) & (p < 0.8)).sum(d).float() / 80),
        dr.float().mean(d),
        road_paint.sum(d) / (dr.sum(d) + 16),
        entropy.mean(d),
    ]
    return torch.stack(single + views(net, x, p, m), 1).cpu().numpy(), np.packbits(
        m.cpu().numpy().reshape(len(x), -1), axis=1
    )


def network(name):
    path = WEIGHTS[name]
    check(sha(path) == HASHES[name], "wrong detector")
    model, rev = load_external_twinlite("medium")
    check(rev == SPEC["repo"], "upstream")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if name == "b0":
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=True)
    return model.cuda().eval()


def run(split, models, enc):
    root = Q / "features"
    marker = root / f"{split}.done"
    code = sha(Path(__file__))
    if marker.exists():
        check(verify(marker)["code"] == code, "source changed")
        return
    ds = Dataset(split)
    paths = []
    buf = []
    offset = 0
    loader = DataLoader(
        ds,
        batch_size=16,
        shuffle=False,
        num_workers=2,
        prefetch_factor=2,
        pin_memory=True,
    )
    start = time.perf_counter()
    for b in loader:
        x = b.permute(0, 3, 1, 2).contiguous().cuda(non_blocking=True).float() / 255.0
        batch = {}
        for name, net in models.items():
            if split != "val" and name == "public":
                continue
            drive, lane = net(x)
            base = binary_features(enc, x, drive, lane)[:, SUBSET]
            columns, mask = extra(net, x, drive, lane)
            batch["x_" + name] = np.column_stack([base, columns])
            batch["p_" + name] = mask
        buf.append(batch)
        if len(buf) == 32 or offset + 16 * len(buf) >= len(ds):
            data = {k: np.concatenate([v[k] for v in buf]) for k in batch}
            check(
                all(np.isfinite(v).all() for v in data.values()), "nonfinite features"
            )
            end = offset + len(data["x_b0"])
            dst = root / f"{split}_{offset:05}.npz"
            save(dst, ids=ds.ids[offset:end], **data)
            paths.append(dst)
            print(split, end, round(time.perf_counter() - start, 1), flush=True)
            buf = []
            offset = end
    check(offset == len(ds), "missing images")
    seal(
        marker,
        paths,
        code=code,
        rows=offset,
        weights=HASHES,
        unix=time.time(),
        gpu=torch.cuda.get_device_name(),
        seconds=time.perf_counter() - start,
    )
    ds.fp.close()


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    models = {m: network(m) for m in HASHES}
    enc = encoder(True)
    for split in ("gp", "val", FRESH):
        run(split, models, enc)


if __name__ == "__main__":
    main()
