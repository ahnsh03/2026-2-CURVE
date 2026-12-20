"""B1 marking labels. The range gate and the training support have different meanings."""
import functools
import json
from pathlib import Path
import sys
import zlib

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))
from camera_semantic_perception.geometry import compute_letterbox_geometry

from archive_input import check, sha

cv2.setNumThreads(1)
GRID = (384, 640)
NAMES = ('background', 'white_lane', 'yellow_lane', 'stopline', 'road_sign')
IGNORE = 255
PLANES = ('marking', 'train_valid', 'eval_valid', 'drivable', 'drive_valid', 'visible_lane')
RIG_HASH = '15fa27caaabc196ba2982b475d181bfca7488b522be15d40fb7995f5306e5d96'
PALETTE_HASH = '1031d48ff545af093a3ec0703bc977266c92b45666641bf89806fd0e4f3fd3f6'


def decode(buf):
    a = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    check(a is not None and a.dtype == np.uint8, 'invalid source image')
    return a


def encode(a):
    ok, buf = cv2.imencode('.png', a, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    check(ok, 'PNG encode')
    return buf.tobytes()


class Recipe:
    def __init__(self, root):
        rig = root / 'rig.json'
        palette = root / 'palette.json'
        check(sha(rig) == RIG_HASH and sha(palette) == PALETTE_HASH, 'wrong rig or palette')
        self.cameras = json.loads(rig.read_text())['cameras']
        self.lut = np.full(1 << 24, IGNORE, np.uint8)
        for name, (r, g, b) in json.loads(palette.read_text()).items():
            self.lut[r << 16 | g << 8 | b] = NAMES.index(name) if name in NAMES else 0

    def semantic(self, bgr):
        check(bgr.ndim == 3 and bgr.shape[2] in (3, 4), 'expected a Semantic palette PNG')
        if bgr.shape[2] == 3:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
        raw = bgr.view('<u4')[:, :, 0]
        ids = self.lut[raw & 0xffffff]
        ids[raw < 0xff000000] = IGNORE
        return ids

    @functools.lru_cache(maxsize=3)
    def projection(self, view):
        """Express the side camera ray's optical depth along the front optical axis."""
        front, cam = self.cameras['front'], self.cameras[view]
        w, h = cam['size']
        check(cam['max_depth'] == 100 and cam['rpy'][0] == 0, 'unverified camera')
        pitch, yaw = np.deg2rad(cam['rpy'][1:])
        f = .5 * w / np.tan(np.deg2rad(cam['h_fov'] / 2))
        x = (np.arange(w) - w / 2) / f
        y = (np.arange(h) - h / 2) / f
        pf = np.deg2rad(front['rpy'][1])
        ref = np.array([np.cos(pf), 0., -np.sin(pf)])
        axial = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)])
        right = np.array([np.sin(yaw), -np.cos(yaw), 0])
        down = np.cross(axial, right)
        rate = (ref @ axial) + (ref @ right) * x[None, :] + (ref @ down) * y[:, None]
        bias = (np.array(cam['xyz']) - front['xyz']) @ ref
        return rate.astype(np.float32) * (100 / 255), float(bias)

    def inside(self, depth, view, limit=30):
        check(view in ('front', 'left', 'right'), view)
        check(depth.shape == tuple(reversed(self.cameras[view]['size'])), 'depth shape')
        if view == 'front':
            return (depth > 0) & (depth <= limit * 255 // 100)
        scale, offset = self.projection(view)
        z = depth * scale + offset
        return (depth > 0) & (z > 0) & (z <= limit)


def targets(ids, inside):
    """Ignore out-of-range foreground, supervise recognized background even at depth 0."""
    check(inside.shape == ids.shape and inside.dtype == bool, 'range shape/type')
    train = ids.copy()
    train[~inside & (ids != 0)] = IGNORE
    return train, inside & (ids != IGNORE)


def control(ids):
    """Collapse road signs only AFTER distance filtering, preserving every ignore pixel."""
    return np.where(ids == 4, np.uint8(0), ids)


def letterbox(native, pad=0):
    geo = compute_letterbox_geometry(native.shape, GRID)
    h, w = geo.resized_hw
    x, y = geo.pad_ltrb[:2]
    arr = np.full(GRID, pad, np.uint8)
    arr[y:y+h, x:x+w] = cv2.resize(native, (w, h), interpolation=cv2.INTER_NEAREST)
    return arr


def grid_planes(train, evaluation, old30):
    """Use legacy bits only to verify the frozen grid and preserve independent heads."""
    target = letterbox(train, IGNORE)
    valid = target != IGNORE
    target[~valid] = 0
    ev = letterbox(evaluation.astype(np.uint8))
    check(np.array_equal(ev, (old30 & 4) != 0), 'evaluation geometry drift')
    check(not np.any(((old30 & 3) != control(target)) & (ev > 0)), 'evaluation class drift')
    return np.stack((target, valid, ev, (old30 >> 3) & 1, (old30 >> 4) & 1, (old30 >> 5) & 1))


def grid_from_bytes(raw, classes=5):
    check(classes in (4, 5), 'marking class count')
    data = np.frombuffer(zlib.decompress(raw), dtype=np.uint8).reshape(len(PLANES), *GRID).copy()
    if classes == 4:
        data[0] = control(data[0])
    return data
