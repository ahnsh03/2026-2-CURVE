"""Camera-independent context and lane cues. The GPU receives RGB only."""
import io
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from bddio import Pictures, check, save, seal, sha, verify
from common.bridge import load_target_model
from geometry_design import SUBSET
from geometry_extract import encoder
from grid_local import cells, local_features
from predict import binary_features
from role_plan import CP, H, PLAN, SPLITS


def tiny_fraction(mask):
    # Fraction of lane mass in disconnected fragments smaller than 20 pixels.
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    n = stats[1:, cv2.CC_STAT_AREA]
    return n[n < 20].sum() / max(1, n.sum())


def additional(x, drive, lane, local, masks):
    rgb = x[:, :, 12:372]
    gray = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    high, low = rgb.amax(1), rgb.amin(1)
    gray1, gray2 = gray[:, :90], gray[:, 90:180]
    edges2 = (gray2[:, 1:, 1:] - gray2[:, :-1, 1:]).abs() + (
        gray2[:, 1:, 1:] - gray2[:, 1:, :-1]
    ).abs()
    m = (lane[:, :, 12:372].argmax(1) == 1).float()
    road = (drive[:, :, 12:372].argmax(1) == 1).float()
    bg = F.avg_pool2d(gray[:, None], 13, stride=1, padding=6, count_include_pad=False)[:, 0]
    c = (gray - bg) / (0.05 + gray + bg)
    paint = ((high - low) < (0.4 * high + 0.02)) | (
        (rgb[:, 0] > rgb[:, 2]) & (rgb[:, 1] > rgb[:, 2] * 1.25)
    )
    ridge = (c > 0.08) & (gray - bg > 0.025) & paint
    uncovered = ridge * (1 - F.max_pool2d(m[:, None], 3, 1, 1)[:, 0]) * road
    missed = cells(uncovered)
    mass = cells(m)
    ctx = torch.stack([
        gray1.mean((1, 2)),
        ((high - low) / (high + 1.e-6))[:, :90].mean((1, 2)),
        (gray1 > 0.95).float().mean((1, 2)),
        gray2.std((1, 2), unbiased=False),
        (edges2 > 0.10).float().mean((1, 2)),
        torch.log1p(mass[:, 1].sum(1) / 80),
    ], dim=1)
    cover = (m[:, 180:].sum(2) > 0).float().mean(1)
    raw = torch.cat([ctx, missed.flatten(1), mass.flatten(1), cover[:, None]], dim=1).cpu().numpy()
    misses, totals = [a.reshape(-1, 4, 2).astype(float) for a in (raw[:, 6:14], raw[:, 14:22])]
    a = local[:, :40].reshape(-1, 4, 2, 5)
    columns = list(raw[:, :6].T)
    for r in (2, 3):
        for side in (0, 1):
            columns.extend(a[:, r, side, 1:4].T)
            columns.append(np.log1p(misses[:, r, side] / 80))
        columns.append(a[:, r, :, 4].mean(1))

    def contrast(u, v):
        return (u - v) / (u + v + 80)

    columns.extend([local[:, 41], local[:, 43], contrast(misses[:, 3].sum(1), misses[:, 2].sum(1))])
    for r in (2, 3):
        columns.extend([np.abs(contrast(totals[:, r, 0], totals[:, r, 1])),
                        np.abs(a[:, r, 0, 2] - a[:, r, 1, 2])])
    columns.extend([raw[:, 22], np.array([tiny_fraction(v[180:]) for v in masks])])
    return np.column_stack(columns)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    check(sha(CP)==PLAN['checkpoint'], "wrong checkpoint")
    out=H/"features"
    enc = encoder(True)
    net = load_target_model(CP, "cuda", weights="model").model
    version=sha(Path(__file__))
    for split in SPLITS:
        marker = out / f"{split}.done"
        if marker.exists():
            check(verify(marker)["code"]==version, "extractor changed")
            continue
        ds = Pictures(split)
        with open_ds(ds) as buf:
            ds.fp=buf
            loader = DataLoader(ds,batch_size=8,num_workers=2,pin_memory=True,prefetch_factor=2)
            parts, pending, offset = [], [], 0
            start=time.time()
            for batch in loader:
                x=batch.cuda(non_blocking=True).permute(0,3,1,2).float().mul_(1/255)
                dr, lane=net(x)
                m=(lane[:,:,12:372].argmax(1)==1).cpu().numpy().astype(np.uint8)
                global11=binary_features(enc,x,dr,lane)[:,SUBSET]
                local, entropy=local_features(x,dr,lane)
                extra=additional(x,dr,lane,local,m)
                check(extra.shape==(len(x),33), "unexpected dimension")
                pending.append(dict(global11=global11,local=local,extra=extra,entropy=entropy,
                                    masks=np.packbits(m.reshape(len(m),-1),axis=1)))
                if len(pending)==64 or offset+len(pending)*8>=len(ds):
                    data={k:np.concatenate([q[k] for q in pending]) for k in pending[0]}
                    end=offset+len(data['masks'])
                    check(all(np.isfinite(v).all() for v in data.values()), "nonfinite")
                    part=out/f"{split}_{offset:05}.npz"
                    save(part,ids=ds.ids[offset:end],**data)
                    parts.append(part)
                    print(split, end, round(time.time()-start,1),"s",flush=True)
                    pending=[]
                    offset=end
            check(offset==len(ds), "incomplete features")
        ds.fp=None
        del buf, ds, loader
        seal(marker,parts,code=version,checkpoint=PLAN['checkpoint'],count=offset,torch=torch.__version__)


def open_ds(ds):
    from bddio import D
    return io.BytesIO((D/(ds.split+".jpgs")).read_bytes())



if __name__=="__main__":
    main()
