"""Build the ordered feature matrix once for live scoring and RGB replay."""
import numpy as np

from .compact_environment import RAW_COLUMNS
from .gp22_features import COLUMNS, GP22Features
from .roi10 import reduce_heads
from .selected_region_features import extract_selected_features


class ReviewFeatures:
    def __init__(self, profile, columns, device, *, use_gp22):
        self.profile = profile
        self.gp22 = GP22Features(profile, device) if use_gp22 else None
        self.other = [n for n in columns if not use_gp22 or n not in COLUMNS]
        self.rgb_only = set(self.other).issubset(RAW_COLUMNS)
        names = list(COLUMNS) + self.other if use_gp22 else self.other
        self.order = [names.index(n) for n in columns]

    def __call__(self, images, drive, mark, items):
        blocks = []
        if self.gp22 is not None:
            blocks.append(self.gp22(images, drive, mark))
        if self.other:
            if not self.rgb_only:
                drivable = drive.argmax(1).cpu().numpy()
                probability = mark.float().softmax(1).cpu().numpy()
            rows = []
            for i, item in enumerate(items):
                maps = prob = None
                if not self.rgb_only:
                    prob = probability[i]
                    maps = reduce_heads(drivable[i], prob, item['geometry'])
                rows.append(extract_selected_features(
                    item['rgb'], maps, self.profile, self.other, marking_probability=prob))
            blocks.append(np.stack(rows))
        return np.column_stack(blocks)[:, self.order]
