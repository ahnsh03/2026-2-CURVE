"""Image-only measurements at 640x360 on the original model input and aligned views."""

import numpy as np
import torch
import torch.nn.functional as F

SCOPES = ("all", "near", "far", "off", "road", "left", "right", "middle", "bottom")
VIEWS = ("flip", "shift", "light")


def regions(profile, device):
    roi = profile.native[::2, ::2]
    y = np.arange(360)[:, None]
    left, right = roi == 6, roi == 7
    near, far = left | right, (roi == 4) | (roi == 5)
    full = np.ones_like(near)
    masks = np.stack(
        [full, near, far, ~(near | far), near | far, left, right, near & (y < 260), near & (y >= 260)]
    )
    return torch.as_tensor(masks.reshape(len(SCOPES), -1).T.copy(), device=device, dtype=torch.float32)


def aligned(net, x, view):
    if view == "flip":
        logits = net(x.flip(3))[1].flip(3)
    elif view == "shift":
        # Four pixels to the right, inverse warp and mask out the unrecoverable last four.
        warped = F.pad(x[:, :, :, :-4], (4, 0, 0, 0), mode="replicate")
        logits = net(warped)[1].roll(-4, dims=3)
    elif view == "light":
        warped = x.clone()
        warped[:, :, 12:372] = x[:, :, 12:372].pow(0.65)
        logits = net(warped)[1]
    else:
        raise ValueError(view)
    return logits.float()[:, :, 12:372]


def lane_class(logits):
    cls = logits.argmax(1)
    return (cls == 1) | (cls == 2)


def measure(x, marking, drive, masks, alternates):
    """Per-scope sufficient statistics. Column transforms are defined in designs.py."""
    logits = marking.float()[:, :, 12:372]
    probs = logits.softmax(1)
    p = probs[:, 1] + probs[:, 2]
    lane = lane_class(logits)
    m = lane.float()
    out = {}

    def total(a):
        return a.float().flatten(1) @ masks

    def wide(a, width):
        return F.max_pool2d(a[:, None].float(), width, stride=1, padding=width // 2)[:, 0]

    def mean(a, width):
        return F.avg_pool2d(a[:, None], width, stride=1, padding=width // 2, count_include_pad=False)[
            :, 0
        ]

    def add(key, value):
        out[key] = total(value)

    add("area", torch.ones_like(m))
    add("mass", m)
    add("yellow", (logits.argmax(1) == 2))
    add("stop", (logits.argmax(1) == 3))
    add("outside", m * (drive[:, :, 12:372].argmax(1) == 0))
    dilated = wide(m, 3)
    eroded = 1 - wide(1 - m, 3)
    add("core", eroded)
    add("border", dilated - eroded)
    add("perimeter_x", (m - m.roll(1, 2)).abs())
    add("perimeter_y", (m - m.roll(1, 1)).abs())
    add("uncertain", (p > 0.25) & (p < 0.75))
    add("weak", lane & (p < 0.80))
    add("strong", lane & (p > 0.95))
    add("yellow_p", probs[:, 2])
    add("fringe", (p > 0.2) & ~lane)
    add("remote", (p > 0.2) & (dilated == 0))
    add("ambiguity", p * (1 - p))
    add("stop_uncertain", probs[:, 3] * (1 - probs[:, 3]))
    # Score both sides of the decision boundary, with different probability sharpening.
    for degree in (1, 2, 4):
        q = p if degree == 1 else p.pow(degree) / (p.pow(degree) + (1 - p).pow(degree))
        add(f"in{degree}", m * q)
        add(f"out{degree}", (1 - m) * q)
    add("core_weak", eroded * (1 - p))
    add("remote_prob", (1 - dilated) * p.square())

    rgb = x[:, :, 12:372]
    gray = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    bg = mean(gray, 13)
    contrast = (gray - bg) / (0.05 + gray + bg)
    high = rgb.max(1).values
    low = rgb.min(1).values
    paint = ((high - low) < (0.4 * high + 0.02)) | (
        (rgb[:, 0] > rgb[:, 2]) & (rgb[:, 1] > rgb[:, 2] * 1.25)
    )
    ridge = (contrast > 0.08) & (gray - bg > 0.025) & paint
    edge = (gray - gray.roll(1, 2)).abs() + (gray - gray.roll(1, 1)).abs()
    add("gray", gray)
    add("gray2", gray.square())
    add("dark", gray < 0.16)
    add("texture", edge)
    add("lane_bright", m * gray)
    add("lane_contrast", m * contrast)
    add("lane_edge", m * edge)
    add("ridge", ridge)
    add("unsupported", m * (1 - wide(ridge, 3)))
    add("uncovered", ridge * (1 - dilated))
    # Confidence and RGB evidence just outside the mask, beyond a one-pixel tolerance.
    add("missed_paint", ridge * (1 - dilated) * p)
    add("off_edge", edge * (1 - dilated))
    for view, other in alternates:
        v = lane_class(other).float()
        if view == "shift":
            v[:, :, -4:] = m[:, :, -4:]
        add(view + "_added", (1 - m) * v)
        add(view + "_lost", m * (1 - v))
        add(view + "_new", (1 - dilated) * v)
        add(view + "_gone", m * (1 - wide(v, 3)))
    result = torch.stack(list(out.values()), dim=2)
    names = [scope + "." + key for scope in SCOPES for key in out]
    return result.flatten(1), names, lane
