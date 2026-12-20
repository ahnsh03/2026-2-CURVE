"""Read-only joint GP display. Independent of ROS, wall clock and file storage."""

import base64
import binascii
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = "#0b1014"
PANEL = "#121b21"
EDGE = "#2b3a42"
TEXT = "#f1f6f8"
MUTED = "#a0b2bc"
TEAL = "#57e3bf"
AMBER = "#ffbb62"
RED = "#ff6e64"
BLUE = "#8abfff"
# RGB colors for background, white line, yellow line, stop line, road symbol.
PALETTE = np.uint8(
    [[4, 8, 11], [248, 250, 251], [255, 207, 62], [255, 91, 83], [109, 193, 255]]
)
FONTS = Path("/usr/share/fonts/truetype/dejavu")
AUDIT = "GT_label_acquisition_not_failure"


@lru_cache(maxsize=32)
def font(size, bold=False):
    fn = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    return ImageFont.truetype(str(FONTS / fn), size)


def text(draw, x, baseline, value, size=16, color=TEXT, bold=False, align="left"):
    f = font(size, bold)
    if align == "right":
        width = f.getlength(value) if hasattr(f, "getlength") else f.getsize(value)[0]
        x -= round(width)
    draw.text((x, baseline - f.getmetrics()[0]), value, font=f, fill=color)


def number(v, digits=3):
    return f"{v:.{digits}f}" if v is not None and math.isfinite(v) else "--"


def recording_state(status, fresh):
    """Status comes from the writer, never directly from predicted IoU."""
    if status.get("recording_blocked_reason"):
        return "WRITE BLOCKED", RED
    if status.get("recording"):
        purposes = status.get("recording_purposes") or []
        if purposes and all(p == AUDIT for p in purposes):
            return "REC / GT AUDIT", BLUE
        if status.get("predicted_failure_episode_active"):
            return "REC / REVIEW", RED
        return "REC / POST-ROLL", RED
    if status.get("predicted_failure_episode_active"):
        return "WAITING TO WRITE", AMBER
    if status.get("last_error"):
        return "SERVICE WARNING", AMBER
    return ("MONITORING", TEAL) if fresh else ("WAITING FOR DATA", MUTED)


def appearance(p):
    if p.get("environment_ood"):
        return "OUT OF RANGE / OOD"
    k = p.get("environment_cluster")
    if k is None:
        return "--"
    bands = ("DARK", "DARK", "MIXED", "BRIGHT", "BRIGHT")
    group = p.get("IoU_reference_group")
    label = f"{bands[k]}  C{k}" if 0 <= k < len(bands) else f"C{k}"
    return f"{label} / G{group}" if group is not None else label


def marker(draw, x, y, w, value, threshold, color):
    draw.rectangle((x, y, x + w - 1, y + 7), fill=EDGE)
    if value is not None and value > 0:
        width = max(1, round(w * min(1, value)))
        draw.rectangle((x, y, x + width - 1, y + 7), fill=color)
    if threshold is not None:
        at = x + round((w - 1) * max(0, min(1, threshold)))
        draw.line((at, y - 5, at, y + 12), fill=AMBER, width=3)


def plot(draw, points, now):
    """Plot once per accepted frame. Break lines across stale inputs."""
    text(draw, 24, 595, "LANE IoU", 17, TEXT, True)
    text(draw, 120, 595, "/  15 s", 15, MUTED)
    draw.line((601, 589, 625, 589), fill=TEAL, width=3)
    text(draw, 635, 594, "Estimate", 14, MUTED)
    draw.line((731, 589, 755, 589), fill=AMBER, width=2)
    text(draw, 765, 594, "Cutoff", 14, MUTED)
    x0, x1 = 65, 849
    y0, y1 = 609, 681
    for v in (0, 0.5, 1):
        y = y1 - round((y1 - y0) * v)
        draw.line((x0, y, x1, y), fill=EDGE)
        text(draw, 54, y + 5, f"{v:.1f}", 13, MUTED, align="right")
    for i in range(4):
        x = x0 + round((x1 - x0) * i / 3)
        draw.line((x, y0, x, y1), fill=EDGE)
        text(
            draw,
            x if i == 0 else x - 14 if i < 3 else x - 25,
            703,
            ("-15s", "-10s", "-5s", "now")[i],
            13,
            MUTED,
        )
    prev = None
    for ts, mu, cut in points:
        if not 0 <= now - ts <= 15:
            continue
        x = x1 - round((now - ts) / 15 * (x1 - x0))
        y = y1 - round((y1 - y0) * min(1, max(0, mu)))
        cy = None if cut is None else y1 - round((y1 - y0) * min(1, max(0, cut)))
        if prev and 0 < ts - prev[0] <= 2:
            _, px, py, pc = prev
            if pc is not None and cy is not None:
                draw.line(((px, pc), (x, pc), (x, cy)), fill=AMBER, width=2)
            draw.line((px, py, x, y), fill=TEAL, width=3)
        else:
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=TEAL)
        prev = ts, x, y, cy
    if prev and now - prev[0] <= 2:
        _, x, y, _ = prev
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=TEAL)


def decode_mask(encoded):
    if not encoded:
        return None
    try:
        bits = base64.b64decode(encoded, validate=True)
        if not bits:
            return None
        mask = cv2.imdecode(np.frombuffer(bits, np.uint8), cv2.IMREAD_GRAYSCALE)
    except (cv2.error, binascii.Error, ValueError, TypeError):
        return None
    if mask is None or mask.shape != (360, 640) or mask.max() >= len(PALETTE):
        return None
    return PALETTE[cv2.resize(mask, (368, 207), interpolation=cv2.INTER_NEAREST)]


def camera(canvas, draw, source, mode, fresh, now):
    rect = (16, 74, 863, 550)
    draw.rectangle(rect, fill=PANEL)
    paired = mode == "paired_prediction"
    bgr = None
    current = source and now - source.get("elapsed", now) <= 2
    if current and source.get("data") and (not paired or fresh):
        bgr = cv2.imdecode(np.frombuffer(source["data"], np.uint8), cv2.IMREAD_COLOR)
    if bgr is not None:
        small = cv2.resize(bgr, (848, 477), interpolation=cv2.INTER_AREA)
        canvas.paste(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)), (16, 74))
    else:
        text(
            draw,
            323,
            318,
            "WAITING FOR CAMERA" if not paired else "WAITING FOR PREDICTION",
            18,
            MUTED,
        )
    if bgr is None:
        return
    draw.rectangle((29, 87, 211, 115), fill=BG)
    text(
        draw,
        39,
        107,
        "FRONT  /  PAIRED" if paired else "FRONT  /  LIVE RGB",
        15,
        TEXT,
        True,
    )


def diagnostics(draw, p, acq):
    draw.rectangle((888, 344, 1255, 550), fill=PANEL)
    text(draw, 901, 367, "GP DIAGNOSTICS", 15, BLUE, True)
    errors = p.get("raw_error_task_mean")
    if errors is None:
        errors = p.get("error_task_scores")
    values = errors if errors is not None and len(errors) == 3 else (None, None, None)
    rows = [
        ("Near", number(values[0])),
        ("Far", number(values[1])),
        ("Upper + hood", number(values[2])),
        (
            "Nominal 90% IoU",
            number(p.get("interval90_lower"))
            + " - "
            + number(p.get("interval90_upper")),
        ),
        ("Latent SD", number(p.get("quality_latent_sd"))),
        ("GT info / nats", number(acq.get("information_gain_nats"))),
        ("Pending GT", str(acq.get("pending_audit_labels", "--"))),
    ]
    for i, (key, value) in enumerate(rows):
        y = 393 + 24 * i
        text(draw, 901, y, key, 16, MUTED)
        text(draw, 1241, y, value, 16, TEXT, True, "right")


def recording_detail(draw, status, fresh):
    text(draw, 890, 595, "RECORDER", 16, TEXT, True)
    audit = status.get("GT_audit_recording_enabled", False)
    text(
        draw,
        1254,
        595,
        "GT AUDIT  " + ("ON" if audit else "OFF"),
        14,
        BLUE if audit else MUTED,
        align="right",
    )
    error = status.get("recording_blocked_reason") or status.get("last_error")
    if error:
        message = str(error).replace("_", " ")[:35]
    elif status.get("input_warning"):
        message = (
            "Camera paused"
            if status["input_warning"] == "camera_paused"
            else f"Low camera rate  {status['recent_camera_hz']:.1f} Hz"
        )
    elif status.get("recording"):
        message = (
            "Writing original RGB to disk" if fresh else "Clip open / waiting for input"
        )
        if fresh and status.get("recording_exit_hits"):
            message = f"Writing RGB   Exit hits  {status['recording_exit_hits']} / {status['recording_exit_required']}"
    elif status.get("predicted_failure_episode_active"):
        message = "Review active / no file open"
    elif not fresh:
        message = "Waiting for fresh prediction"
    elif status.get("recording_entry_hits"):
        message = f"Entry hits  {status['recording_entry_hits']} / {status['recording_entry_required']}"
    else:
        message = "RAM buffer only"
    text(
        draw,
        890,
        625,
        message,
        16,
        AMBER if error or status.get("input_warning") else MUTED,
    )
    for i, (title, k) in enumerate(
        [
            ("Clips", "episodes"),
            ("Reviews", "failure_review_requests"),
            ("Audits", "GT_audit_requests"),
        ]
    ):
        x = 890 + 128 * i
        text(draw, x, 671, f"{status.get(k, 0):02d}", 27, TEXT, True)
        text(draw, x, 696, title, 15, MUTED)


def render_lane_hud(
    source, response, status, image_mode, *, points=(), now=0.0, debug=False
):
    canvas = Image.new("RGB", (1280, 720), BG)
    draw = ImageDraw.Draw(canvas)
    age = status.get("source_age_seconds")
    fresh = bool(response and age is not None and 0 <= age <= 2)
    p = response["prediction"] if fresh else {}
    scene = (response.get("scene_review") or {}) if fresh else {}
    mu = p.get("estimated_iou")
    cut = p.get("effective_predicted_IoU_cutoff")
    score = p.get("review_score")
    entry = status.get("recording_entry_score")
    active = (
        status.get("predicted_failure_episode_active")
        and status.get("recording_exit_score") is not None
    )
    threshold = status["recording_exit_score"] if active else entry
    color = AMBER if mu is not None and cut is not None and mu < cut else TEAL
    label, indicator = recording_state(status, fresh)
    draw.line((16, 58, 1263, 58), fill=EDGE)
    draw.line((16, 566, 1263, 566), fill=EDGE)
    draw.line((875, 74, 875, 550), fill=EDGE)
    draw.line((875, 580, 875, 700), fill=EDGE)
    text(draw, 18, 39, "CURVE", 26, TEAL, True)
    text(draw, 115, 38, "/ LANE MONITOR", 18, TEXT, True)
    release = status.get("perception_release") or "research"
    cols = status.get("quality_columns") or "?"
    text(draw, 301, 37, f"{release[:29]}  /  GP {cols} features", 15, MUTED)
    draw.ellipse((891, 23, 904, 36), fill=indicator)
    text(draw, 919, 39, label, 23, indicator, True)
    camera(canvas, draw, source, image_mode, fresh, now)
    text(draw, 890, 93, "ESTIMATED LANE IoU", 16, TEXT, True)
    text(draw, 1255, 93, appearance(p), 15, MUTED, align="right")
    text(draw, 886, 153, number(mu), 53, color, True)
    text(draw, 1254, 145, "CUT " + number(cut, 2), 22, AMBER, True, "right")
    marker(draw, 890, 168, 364, mu, cut, color)
    text(draw, 890, 213, "REVIEW SCORE", 16, TEXT, True)
    condition = (
        "--"
        if mu is None or cut is None
        else ("BELOW CUT" if mu < cut else "AT / ABOVE CUT")
    )
    text(
        draw,
        1254,
        213,
        condition,
        14,
        AMBER if condition == "BELOW CUT" else MUTED,
        align="right",
    )
    text(draw, 887, 257, number(score, 4), 35, TEXT, True)
    text(
        draw,
        1254,
        254,
        ("EXIT " if active else "ENTER ") + number(threshold, 5 if active else 4),
        17,
        AMBER,
        True,
        "right",
    )
    marker(
        draw,
        890,
        272,
        364,
        score,
        threshold,
        TEAL if score is None or threshold is None or score < threshold else AMBER,
    )
    if debug:
        text(draw, 890, 324, "RAW SPATIAL SCORES", 15, MUTED, True)
        diagnostics(draw, p, response.get("acquisition", {}) if fresh else {})
    else:
        text(draw, 890, 324, "PREDICTED MASK", 15, MUTED, True)
        mask = (
            decode_mask(
                response.get("marking_class_mask_png")
                or scene.get("marking_class_mask_png")
            )
            if fresh
            else None
        )
        if mask is None:
            draw.rectangle((888, 344, 1255, 550), fill=PANEL)
            text(
                draw,
                957,
                455,
                "NO FRESH PREDICTION" if not fresh else "MASK UNAVAILABLE",
                17,
                MUTED,
            )
        else:
            canvas.paste(Image.fromarray(mask), (888, 344))
            if not np.any(mask[:, :, 0] != PALETTE[0, 0]):
                text(draw, 972, 455, "NO MARKINGS", 17, MUTED)
    age_label = (
        f"AGE {round(age * 1000)} ms"
        if fresh
        else ("STALE" if age is not None else "WAITING")
    )
    text(draw, 1254, 324, age_label, 15, MUTED if fresh else AMBER, align="right")
    plot(draw, points, now)
    recording_detail(draw, status, fresh)
    ok, jpeg = cv2.imencode(
        ".jpg",
        cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 92],
    )
    if not ok:
        raise RuntimeError("monitor JPEG encoding failed")
    return jpeg.tobytes()
