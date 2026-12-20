"""Frozen B2 30 m feature order for the single-frame research worker."""

import cv2
import numpy as np

from quality_estimation.compact_environment import RAW_COLUMNS
from quality_estimation.gp22_features import COLUMNS, GP22Features


class B2Appearance:
    """Compute the compact RGB columns without building unrelated road features."""

    columns = (
        "hood.intensity",
        "upper_top_left.intensity",
        "upper_top_right.intensity",
        "hood.dark_fraction",
        "upper_top_left.dark_fraction",
        "upper_top_right.dark_fraction",
        "hood.intensity_p90_minus_p10",
        "upper_top_left.intensity_p90_minus_p10",
        "upper_top_right.intensity_p90_minus_p10",
        "hood.blue_minus_red",
        "upper_top_left.saturation_median",
        "upper_top_right.saturation_median",
    )

    def __init__(self, profile):
        self.masks = tuple(
            profile.small == profile.region_names.index(region)
            for region in ("hood", "upper_top_left", "upper_top_right")
        )
        if not all(mask.shape == (180, 320) and mask.any() for mask in self.masks):
            raise ValueError("invalid B2 appearance regions")

    def __call__(self, rgb):
        if rgb.dtype != np.uint8 or rgb.shape != (720, 1280, 3):
            raise ValueError("expected 1280x720 RGB")
        thumb = cv2.resize(rgb, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY)
        saturation = cv2.cvtColor(thumb, cv2.COLOR_RGB2HSV)[..., 1]
        hood, left, right = self.masks
        values = [gray[mask] for mask in self.masks]
        # Preserve the reference float32 means and interpolation before subtraction.
        intensity = [(v.astype(np.float32) / 255.0).mean() for v in values]
        dark = [(v < 40).mean() for v in values]
        contrast = []
        for v in values:
            lo, hi = np.quantile(v, [0.1, 0.9]) / 255.0
            contrast.append(hi - lo)
        blue_red = (
            thumb[..., 2][hood].astype(np.float32) - thumb[..., 0][hood]
        ) / 255.0
        sat = [np.median(saturation[mask]) / 255.0 for mask in (left, right)]
        return np.asarray(
            [*intensity, *dark, *contrast, blue_red.mean(), *sat], dtype=np.float32
        )


class B2Features:
    def __init__(self, profile, columns, device):
        expected = COLUMNS + B2Appearance.columns
        if tuple(columns) != expected or B2Appearance.columns != tuple(RAW_COLUMNS):
            raise ValueError("unexpected B2 feature order")
        self.gp22 = GP22Features(profile, device, marking_classes=5)
        self.appearance = B2Appearance(profile)

    def __call__(self, images, drive, mark, items):
        quality = self.gp22(images, drive, mark)
        environment = np.stack([self.appearance(item["rgb"]) for item in items])
        return np.column_stack((quality, environment))
