"""Paired live frame view. Every numeric readout comes from the current B0/GP response."""

import base64
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from quality_estimation.spatial_features import SpatialProfile
from quality_estimation.review_targets import IMAGE_BANDS

ROOT = Path(__file__).resolve().parents[3]
BG, CARD, LINE = "#0c161a", "#15252b", "#31444c"
INK, MUTED, AQUA, WARM, RED = "#f3f9f8", "#b2c6cd", "#53e4c7", "#ffab6c", "#ff665d"
FONTS = Path("/usr/share/fonts/truetype/ubuntu")
ROI = SpatialProfile.load().native[::2, ::2]


@lru_cache(maxsize=64)
def face(size, kind):
    fonts = dict(
        body="Ubuntu-R", label="Ubuntu-M", bold="Ubuntu-B", mono="UbuntuMono-B"
    )
    font = ImageFont.truetype(str(FONTS / (fonts[kind] + ".ttf")), size)
    if hasattr(font, "set_variation_by_name"):
        font.set_variation_by_name(
            dict(body="Regular", label="Medium", bold="Bold", mono="Bold")[kind]
        )
    return font


def text(draw, x, y, msg, size=30, color=INK, kind="label", right=False):
    draw.text(
        (x, y), msg, fill=color, font=face(size, kind), anchor="rm" if right else "lm"
    )


def bar(draw, x, y, w, fraction, color, marker=None, h=14):
    draw.rounded_rectangle((x, y, x + w, y + h), h // 2, fill="#35474f")
    n = round(w * np.clip(fraction, 0, 1))
    if n:
        draw.rounded_rectangle((x, y, x + n, y + h), min(h, n) // 2, fill=color)
    if marker is not None:
        tick = int(x + w * marker)
        draw.rounded_rectangle((tick - 2, y - 8, tick + 2, y + h + 8), 2, fill=INK)


@lru_cache(maxsize=1)
def backdrop():
    canvas = Image.new("RGB", (1920, 1080), BG)
    draw = ImageDraw.Draw(canvas)
    icon = (
        Image.open(ROOT / "sites/showcase/dist/assets/icon.png")
        .convert("RGBA")
        .resize((68, 68), Image.Resampling.LANCZOS)
    )
    canvas.paste(icon, (34, 19), icon)
    text(draw, 114, 51, "CURVE", 48, INK, "bold")
    draw.line((312, 30, 312, 77), LINE, 2)
    text(draw, 347, 54, "Lane quality monitor", 36, INK)
    text(draw, 1486, 54, "B0   /   GP 22", 30, MUTED, "mono", True)
    draw.line((40, 105, 1880, 105), LINE, 2)
    draw.rounded_rectangle((40, 134, 1320, 930), 18, fill=CARD)
    text(draw, 68, 171, "Front camera", 30)
    draw.rounded_rectangle((886, 165, 926, 176), 5, fill=AQUA)
    text(draw, 943, 171, "Lane overlay on road ROIs", 27, INK)
    for y1, y2 in [(134, 462), (482, 780), (800, 1044)]:
        draw.rounded_rectangle((1346, y1, 1880, y2), 18, fill=CARD)
    text(draw, 1380, 182, "Estimated lane IoU", 34, INK, "bold")
    text(draw, 1846, 182, "30 m", 29, MUTED, "label", True)
    text(draw, 1380, 525, "Review priority", 34, INK, "bold")
    text(draw, 1380, 846, "GP error score", 28, INK, "bold")
    text(draw, 1846, 846, "Raw lane px", 25, MUTED, "label", True)
    for j, name in enumerate(["Near road", "Far road", "Upper + hood"]):
        y = 905 + j * 53
        text(draw, 1380, y, name, 26, INK)
    return canvas


def measures(result):
    raw = base64.b64decode(result["marking_class_mask_png"])
    mask = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert mask.shape == ROI.shape
    lane = (mask == 1) | (mask == 2)
    histogram = np.bincount(ROI[lane], minlength=9)
    pixels = [
        int(histogram[list(IMAGE_BANDS[k])].sum()) for k in ("near", "far", "offroad")
    ]
    assert sum(pixels) == int(lane.sum())
    return lane, pixels


def render(item, result, state):
    if result["source_id"] != item["source_id"] or result["uses_ground_truth"]:
        raise ValueError("unpaired monitor frame")
    p = result["prediction"]
    recording = state["recording"]
    active = state["predicted_failure_episode_active"]
    color = RED if recording else AQUA
    canvas = backdrop().copy()
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle(
        (1538, 21, 1880, 87), 33, fill="#50292c" if recording else "#123f3c"
    )
    d.ellipse((1568, 43, 1590, 65), fill=color)
    text(d, 1612, 52, "RECORDING" if recording else "MONITORING", 37, color, "bold")
    lane, pixels = measures(result)
    camera = cv2.imdecode(np.frombuffer(item["data"], np.uint8), cv2.IMREAD_COLOR)
    mask = cv2.resize(
        (lane & (ROI >= 4) & (ROI <= 7)).astype(np.uint8),
        (1280, 720),
        interpolation=cv2.INTER_NEAREST,
    )
    outline = cv2.dilate(mask, np.ones((3, 3), np.uint8)) - mask
    camera[outline > 0] = (75, 80, 9)
    camera[mask > 0] = (199, 236, 54)
    canvas.paste(Image.fromarray(cv2.cvtColor(camera, cv2.COLOR_BGR2RGB)), (40, 210))
    mu, cutoff = p["estimated_iou"], p["review_threshold"]
    below = p["quality_below_cutoff"]
    hue = WARM if below else AQUA
    text(d, 1377, 268, f"{mu:.1%}", 90, hue, "bold")
    bar(d, 1380, 335, 466, mu, hue, cutoff)
    text(d, 1380, 387, "Appearance cutoff", 26, MUTED)
    text(d, 1846, 387, f"{cutoff:.0%}", 29, INK, "label", True)
    text(d, 1380, 427, "90% prediction interval", 25, MUTED)
    text(
        d,
        1846,
        427,
        f"{p['interval90_lower']:.0%} – {p['interval90_upper']:.0%}",
        27,
        INK,
        "label",
        True,
    )
    priority, entry = p["review_score"], state["recording_entry_score"]
    accent = RED if priority >= entry else (WARM if below else INK)
    text(d, 1380, 605, f"{priority * 100:.1f}", 75, accent, "bold")
    text(d, 1846, 610, "/ 100", 37, MUTED, "label", True)
    bar(d, 1380, 665, 466, priority, accent, entry)
    text(d, 1380, 717, f"Start at {100 * entry:.2f} for 2 frames", 26, MUTED)
    text(d, 1380, 751, "IoU below cutoff" if below else "IoU meets cutoff", 25, hue)
    for j, (value, px) in enumerate(zip(p["error_task_scores"], pixels)):
        y = 905 + j * 53
        bar(d, 1563, y - 5, 85, value, WARM if value >= 0.5 else AQUA, h=10)
        text(d, 1730, y, f"{value:.2f}", 27, INK, "mono", True)
        text(d, 1846, y, f"{px:,}", 27, MUTED, "mono", True)
    if recording:
        line = "Saving a review clip" if active else "Saving post-event context"
        info = "Sustained high priority" if active else "Review trigger cleared"
    elif state.get("recording_blocked_reason"):
        line, info = "Recording unavailable", "Check storage"
    elif priority >= entry:
        line, info = "Checking next frame", "High review priority"
    else:
        line, info = "Watching for lane errors", "No clip in progress"
    d.ellipse((49, 980, 73, 1004), fill=color)
    text(d, 94, 990, line, 37, color, "bold")
    text(d, 1315, 991, info, 30, MUTED, "body", True)
    bgr = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
    return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 97])[
        1
    ].tobytes(), pixels
