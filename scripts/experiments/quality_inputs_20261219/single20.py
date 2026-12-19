"""Independent 20-column experimental adapter. Requires only the normal RGB input and marking logits."""

import numpy as np

SPEC = "L A S P U classes LR Y vertQ"


def transform(totals):
    """Use exactly the same float32 reductions and float64 transforms as the wide measurement pass."""
    a = {k: np.asarray(v, dtype=np.float64) for k, v in totals.items()}
    region = {"near": 1, "far": 2, "left": 5, "right": 6, "middle": 7, "bottom": 8}

    def area(r):
        return np.log1p(a["mass"][:, region[r]] / 80)

    def soft(r):
        i = region[r]
        return a["in1"][:, i] / (a["mass"][:, i] + a["out1"][:, i] + 16)

    t = {k: v[:, 1] for k, v in a.items()}
    n = t["mass"] + 16
    mean = t["gray"] / t["area"]
    return np.column_stack(
        (
            mean,
            np.log1p(100 * t["texture"] / t["area"]),
            np.sqrt(np.maximum(0, t["gray2"] / t["area"] - mean**2)),
            area("near"),
            area("far"),
            soft("near"),
            soft("far"),
            t["lane_contrast"] / n,
            t["lane_edge"] / n,
            np.sqrt(t["unsupported"] / n),
            np.log1p(t["uncovered"] / 80),
            np.log1p(t["missed_paint"] / 2),
            np.log1p(t["stop"] / 50),
            t["yellow"] / n,
            area("left"),
            area("right"),
            area("middle"),
            area("bottom"),
            soft("middle"),
            soft("bottom"),
        )
    )


def extract(x, marking, masks):
    """x in [0,1] and marking logits at B,C,384,640. masks is measurements.regions(profile,device)."""
    import torch
    import torch.nn.functional as F

    if (
        tuple(x.shape[1:]) != (3, 384, 640)
        or tuple(marking.shape) != (len(x), 4, 384, 640)
        or tuple(masks.shape) != (360 * 640, 9)
    ):
        raise ValueError(
            "expected padded 640x384 RGB and marking logits with the nine experimental scopes"
        )
    logits = marking.float()[:, :, 12:372]
    p = logits.softmax(1)
    p = p[:, 1] + p[:, 2]
    cls = logits.argmax(1)
    m = ((cls == 1) | (cls == 2)).float()
    rgb = x[:, :, 12:372]
    gray = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    edge = (gray - gray.roll(1, 2)).abs() + (gray - gray.roll(1, 1)).abs()
    bg = F.avg_pool2d(gray[:, None], 13, stride=1, padding=6, count_include_pad=False)[:, 0]
    c = (gray - bg) / (0.05 + gray + bg)
    high = rgb.max(1).values
    low = rgb.min(1).values
    paint = ((high - low) < (0.4 * high + 0.02)) | (
        (rgb[:, 0] > rgb[:, 2]) & (rgb[:, 1] > rgb[:, 2] * 1.25)
    )
    ridge = (c > 0.08) & (gray - bg > 0.025) & paint

    def dilate(a):
        return F.max_pool2d(a[:, None].float(), 3, stride=1, padding=1)[:, 0]

    unmarked = ridge * (1 - dilate(m))
    raw = dict(
        area=torch.ones_like(m),
        mass=m,
        in1=m * p,
        out1=(1 - m) * p,
        stop=cls == 3,
        yellow=cls == 2,
        gray=gray,
        gray2=gray.square(),
        texture=edge,
        lane_contrast=m * c,
        lane_edge=m * edge,
        unsupported=m * (1 - dilate(ridge)),
        uncovered=unmarked,
        missed_paint=unmarked * p,
    )
    batch = torch.stack([v.float().flatten(1) @ masks for v in raw.values()])
    return transform(dict(zip(raw, batch.cpu().numpy(), strict=True)))


def without_lane_contrast(x20):
    """Secondary 17 inputs, dropping 1-based columns 8 to 10 from the primary measurement."""
    if x20.ndim != 2 or x20.shape[1] != 20:
        raise ValueError("expected 20 columns in primary order")
    return np.delete(x20, [7, 8, 9], axis=1)
