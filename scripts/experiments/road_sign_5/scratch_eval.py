"""Fixed evaluation protocol for the five-class front-camera experiment."""

import numpy as np
import torch

from prepare import WEATHER
from run import cropped, stats

PERIODS = ("day", "transition", "night")
BINS = ("zero", "1-99", "100-499", "500+")
HOURS = [list(range(8, 16)), [5, 6, 7, 16, 17, 18], [0, 1, 2, 3, 4, 19, 20, 21, 22, 23]]


def summary(counts):
    # 25 marking entries + 4 drivable entries + frames + empty frames + false alarms.
    if counts[29] == 0:
        return None
    cm = counts[:25].reshape(5, 5)
    da = counts[25:29].reshape(2, 2)
    out = stats(cm)

    def ratio(n, d):
        return float(n / d) if d else None

    names = ("background", "white_lane", "yellow_lane", "stopline", "road_sign")
    ious = [ratio(cm[i, i], cm[i].sum() + cm[:, i].sum() - cm[i, i]) for i in range(5)]
    out.update({name + "_iou": v for name, v in zip(names, ious)})
    out.update(
        miou5=sum(ious) / 5 if None not in ious else None,
        drivable_iou=ratio(da[1, 1], da.sum() - da[0, 0]),
        frames=int(counts[29]),
        empty_frames=int(counts[30]),
        false_alarm_frames=int(counts[31]),
        false_alarm_rate=ratio(counts[31], counts[30]),
        sign_pixels=int(cm[4].sum()),
    )
    return out


def aggregate(cells, sizes):
    w = cells.reshape(6, 24, 32)
    groups = {
        name + "_" + part: summary(w[k, hours].sum(0))
        for k, name in enumerate(WEATHER)
        for part, hours in zip(PERIODS, HOURS)
    }
    scores = [v["road_sign_iou"] for v in groups.values() if v and v["road_sign_iou"] is not None]
    return dict(
        macro_sign_iou=float(np.mean(scores)) if scores else None,
        defined_groups=len(scores),
        pooled=summary(cells.sum(0)),
        environment=groups,
        weather={name: summary(w[i].sum(0)) for i, name in enumerate(WEATHER)},
        area={name: summary(c) for name, c in zip(BINS, sizes)},
        counts_by_cell=cells.tolist(),
    )


def unpack(batch):
    data, cell, px, index = batch
    data = data.cuda(non_blocking=True)
    b = len(data)
    rgb = data[:, :691200].view(b, 360, 640, 3).permute(0, 3, 1, 2)
    x = torch.nn.functional.pad(rgb, (0, 0, 12, 12), value=114).float().mul_(1 / 255.0)
    target = data[:, 691200:].view(b, 360, 640)
    return x, target >> 3, target & 7, cell.numpy(), px.numpy(), index.numpy()


@torch.inference_mode()
def evaluate(net, loader, examples=None, legacy=False):
    net.eval()
    cells = np.zeros((144, 32), dtype=np.int64)
    sizes = np.zeros((4, 32), dtype=np.int64)
    for batch in loader:
        x, d, m, cell, px, ids = unpack(batch)
        da, mark = cropped(net, x)
        if legacy:
            m[m == 4] = 0
        pred = mark.argmax(1).byte()
        code = (m * 5 + pred).cpu().numpy()
        drive = (d * 2 + da.argmax(1).byte()).cpu().numpy()
        for j, (c, n, i) in enumerate(zip(cell, px, ids)):
            cm = np.bincount(code[j].ravel(), minlength=25)
            dc = np.bincount(drive[j].ravel(), minlength=4)
            counts = np.concatenate([cm, dc, [1, int(n == 0), int(n == 0 and cm[4::5].sum() > 0)]])
            cells[c] += counts
            sizes[int(n > 0) + int(n >= 100) + int(n >= 500)] += counts
            if examples is not None:
                tp = int(cm[24])
                fp = int(cm[4:24:5].sum())
                if n >= 100:
                    candidates = [("detected", tp / (n + fp)), ("missed", 1 - tp / n)]
                elif not n:
                    candidates = [("false_alarm", fp)]
                else:
                    candidates = []
                for name, score in candidates:
                    if score > 0 and (name not in examples or score > examples[name][0]):
                        examples[name] = (float(score), int(i), code[j].copy())
    result = aggregate(cells, sizes)
    if legacy:
        return {
            k: v
            for k, v in result["pooled"].items()
            if k
            in (
                "frames",
                "lane_iou",
                "white_lane_iou",
                "yellow_lane_iou",
                "stopline_iou",
                "drivable_iou",
            )
        }
    return result


@torch.inference_mode()
def benchmark(net):
    net.eval()
    x = torch.rand(1, 3, 384, 640, device="cuda")
    for _ in range(20):
        cropped(net, x)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(201)]
    events[0].record()
    for e in events[1:]:
        cropped(net, x)
        e.record()
    torch.cuda.synchronize()
    ms = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
    return dict(
        mean_ms=float(np.mean(ms)),
        p95_ms=float(np.percentile(ms, 95)),
        fps=1000 / float(np.mean(ms)),
        batch=1,
        iterations=200,
    )
