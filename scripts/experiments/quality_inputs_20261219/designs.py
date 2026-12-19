"""Label-free GP feature blocks. Keys are ordered, no inferred thresholds or data fitting."""

import numpy as np
from archive import check

VIEWS = ("flip", "shift", "light")
BASE = tuple(i for i in range(1, 28) if i not in (11, 16))


def columns(data, names):
    """Expand only measurements, never fit labels, environment IDs, or file metadata."""
    raw = dict(zip(names, data["new"].astype(np.float64).T, strict=True))
    out = {f"x{i + 1}": a for i, a in enumerate(data["x"].astype(np.float64).T)}
    out["N"], out["F"] = data["nf"].astype(np.float64).T
    for scope in ("near", "far", "road", "all", "off", "left", "right", "bottom", "middle"):
        a = {k.split(".")[1]: v for k, v in raw.items() if k.startswith(scope + ".")}
        m, area = a["mass"], a["area"]
        s = 16.0

        def put(name, value):
            out[scope + "." + name] = value

        for name, scale in (
            ("mass", 80),
            ("stop", 50),
            ("yellow", 50),
            ("outside", 20),
            ("remote", 10),
            ("remote_prob", 5),
            ("out1", 25),
            ("fringe", 25),
            ("missed_paint", 2),
            ("uncovered", 80),
            ("stop_uncertain", 25),
        ):
            put("log_" + name, np.log1p(a[name] / scale))
        put("density", m / area)
        put("luma", a["gray"] / area)
        put("texture", np.log1p(100 * a["texture"] / area))
        put("shadow", a["dark"] / area)
        put("spread", np.sqrt(np.maximum(0, a["gray2"] / area - (a["gray"] / area) ** 2)))
        put("paint", a["lane_contrast"] / (m + s))
        put("edge", a["lane_edge"] / (m + s))
        put("bright", a["lane_bright"] / (m + s))
        put("unsupported", np.sqrt(a["unsupported"] / (m + s)))
        put("unsure", np.log1p(a["uncertain"] / (m + s)))
        put("entropy", np.log1p(a["ambiguity"] / (m + s)))
        put("miss", np.log1p(10 * a["remote_prob"] / (m + s)))
        put("weak", a["weak"] / (m + s))
        put("strong", a["strong"] / (m + s))
        put("thick", a["core"] / (m + s))
        put("width", a["perimeter_x"] / (m + s))
        put("slope", a["perimeter_y"] / (m + s))
        put("jagged", np.log1p(a["border"] / (m + s)))
        put("core_err", a["core_weak"] / (a["core"] + s))
        put("d_ratio", a["outside"] / (m + s))
        put("yellow", a["yellow"] / (m + s))
        for degree in ("1", "2", "4"):
            inside, outside = a["in" + degree], a["out" + degree]
            put("soft" + degree, inside / (m + outside + s))
            put("purity" + degree, inside / (m + s))
            put("spill" + degree, np.log1p(outside / (m + s)))
        for view in VIEWS:
            if view + "_added" not in a:
                continue
            inc, lost, new, gone = (a[view + "_" + k] for k in ("added", "lost", "new", "gone"))
            # The +16 pseudo-count makes empty-vs-empty agreement high and small masks stable.
            put(view + "_dist", (inc + lost) / (m + inc + s))
            put(view + "_fp", np.log1p(gone / 20))
            put(view + "_fn", np.log1p(new / 20))
            put(view + "_miss", np.log1p(10 * new / (m + s)))
            put(view + "_extra", np.sqrt(gone / (m + s)))
    for left, right in [("left", "right"), ("middle", "bottom")]:
        for key in ("log_mass", "soft1", "strong", "paint", "flip_dist", "light_dist"):
            if left + "." + key in out:
                u, v = out[left + "." + key], out[right + "." + key]
                out[left + ".gap_" + key] = abs(u - v)
                out[left + ".min_" + key] = np.minimum(u, v)
    if "geom" in data:
        from geometry import COLUMNS

        out.update({"mask." + k: v for k, v in zip(COLUMNS, data["geom"].T, strict=True)})
    return out


def old(*idx):
    return tuple("x" + str(i) for i in idx)


def by(region, keys):
    return tuple(s + "." + k for s in region.split() for k in keys.split())


BLOCKS = {
    "original": old(*range(1, 29)),
    "base": old(*BASE),
    "D": old(28),
    "NF": ("N", "F"),
    "drive": old(11, 16),
    "rgb": old(*range(1, 11)),
    "tone": old(1, 2, 3, 4, 5, 10),
    "camera": old(2, 3, 5),
    "scene": old(5, 7, 10),
    "colors": old(1, 2, 9),
    "oldlane": old(*BASE[10:]),
    "top": old(25),
    "native": old(14, 15, 19, 20, 23, 24, 25),
    "L": by("near", "luma texture spread"),
    "weather": by("near off", "luma texture"),
    "lamp": by("near", "luma shadow"),
    "texture": by("near off", "texture"),
    "A": by("near far", "log_mass"),
    "size": by("near", "log_mass"),
    "full": by("all", "log_mass"),
    "sky": by("off", "log_mass"),
    "LR": by("left right", "log_mass"),
    "Y": by("middle bottom", "log_mass"),
    "side": by("left", "gap_log_mass min_soft1"),
    "gap": by("left middle", "gap_log_mass"),
    "count": by("near far", "density"),
    "classes": by("near", "log_stop yellow"),
    "stop": by("near", "log_stop"),
    "yellow": by("near", "yellow"),
    "O": by("near far", "log_outside"),
    "Ofrac": by("near far", "d_ratio"),
    "S": by("near far", "soft1"),
    "Q": by("near", "soft1"),
    "R": by("road", "soft1"),
    "sharp": by("near far", "soft2"),
    "wide": by("near far", "soft4"),
    "prob": by("near", "purity1 spill1"),
    "spill": by("near", "spill1"),
    "amb": by("near", "entropy unsure"),
    "H": by("near", "strong weak"),
    "conf": by("near far", "strong"),
    "err": by("near", "core_err"),
    "weak": by("near", "weak"),
    "global": by("all", "soft1"),
    "sideQ": by("left right", "soft1"),
    "vertQ": by("middle bottom", "soft1"),
    "M": by("near", "log_remote log_remote_prob"),
    "tail": by("near far", "log_remote"),
    "miss": by("near", "miss"),
    "pout": by("near far", "log_out1"),
    "shape": by("near", "thick width slope"),
    "core": by("near", "thick"),
    "contour": by("near", "width slope"),
    "shape2": by("near", "jagged slope"),
    "P": by("near", "paint edge unsupported"),
    "edge": by("near", "edge"),
    "paint": by("near", "paint"),
    "weakRGB": by("near", "unsupported"),
    "paintLR": by("left right", "paint"),
    "bright": by("near", "bright"),
    "U": by("near", "log_uncovered log_missed_paint"),
    "ridge": by("near", "log_missed_paint"),
    "gapRGB": by("near", "log_uncovered"),
    "farP": by("far", "paint unsupported"),
}
for view in VIEWS:
    BLOCKS.update(
        {
            view: by("near", view + "_dist"),
            view + "T": by("near", view + "_miss " + view + "_extra"),
            view + "B": by("near", view + "_fp " + view + "_fn"),
            view + "F": by("far", view + "_dist"),
            view + "Y": by("middle bottom", view + "_dist"),
            view + "LR": by("left right", view + "_dist"),
        }
    )


def expand(spec):
    result = tuple(col for key in spec.split() for col in BLOCKS[key])
    check(len(result) == len(set(result)) and result, spec)
    return result


def views(spec):
    return [v for v in VIEWS if any("." + v + "_" in k for k in expand(spec))]


def matrix(values, spec):
    xx = np.column_stack([values[col] for col in expand(spec)])
    check(np.isfinite(xx).all(), spec)
    return xx


BLOCKS.update(
    {
        "band": by("mask", "road_far horizon"),
        "horizon": by("mask", "horizon"),
        "far30": by("mask", "road_far"),
        "hood": by("mask", "hood"),
        "upper": by("mask", "upper"),
        "rim": by("mask", "side"),
        "path": by("mask", "progress rows"),
        "pieces": by("mask", "islands traces"),
        "parts": by("mask", "fragment largest"),
        "blobs": by("mask", "floating islands"),
        "row": by("mask", "jumps pieces single"),
        "support": by("mask", "rows width75"),
        "longest": by("mask", "progress"),
        "noise": by("mask", "fragment"),
        "breaks": by("mask", "jumps"),
    }
)
