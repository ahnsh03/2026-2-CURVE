"""Four-by-two image measurements on the unpadded RGB grid."""

import torch
import torch.nn.functional as F


def cells(a):
    # Sum each of the eight non-overlapping rectangles in row-major order.
    return a.reshape(-1, 4, 90, 2, 320).sum((2, 4))


def local_features(x, drive, lane):
    rgb = x[:, :, 12:372]
    gray = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    p = lane[:, :, 12:372].softmax(1)[:, 1]
    m = (lane[:, :, 12:372].argmax(1) == 1).float()
    road = (drive[:, :, 12:372].argmax(1) == 1).float()
    bg = F.avg_pool2d(gray[:, None], 13, stride=1, padding=6, count_include_pad=False)[
        :, 0
    ]
    c = (gray - bg) / (0.05 + gray + bg)
    mass = cells(m)
    soft = cells(p * m) / (mass + cells((1 - m) * p) + 16)
    features = torch.stack(
        [
            cells(gray) / 28800,
            torch.log1p(mass / 80),
            soft,
            cells(m * c) / (mass + 16),
            cells(m * (1 - road)) / 28800,
        ],
        dim=3,
    )
    total = mass.sum(2)
    confidence = soft.mean(2)
    diff = (total[:, 2:] - total[:, 1:3]) / (total[:, 2:] + total[:, 1:3] + 80)
    values = torch.cat(
        [features.flatten(1), diff, confidence[:, 2:] - confidence[:, 1:3]], dim=1
    )
    if values.shape != (len(x), 44):
        raise ValueError("unexpected grid shape")
    entropy = -(torch.special.xlogy(p, p) + torch.special.xlogy(1 - p, 1 - p)).mean(
        (1, 2)
    )
    return values.cpu().numpy(), entropy.cpu().numpy()
