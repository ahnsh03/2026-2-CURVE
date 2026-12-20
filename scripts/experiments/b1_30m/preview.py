"""Six-panel diagnostic sheets at fixed scale. Every value comes from the source frame."""

import hashlib
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from archive_input import Study, check, options, read, stream
from masks import (
    Recipe,
    control,
    decode,
    grid_from_bytes,
    grid_planes,
    letterbox,
    targets,
)
from side_radius import RULE, SideRecipe, compare

COLORS = np.zeros((256, 3), np.uint8)
COLORS[[0, 1, 2, 3, 4, 255]] = [
    [23, 35, 49],
    [242, 248, 255],
    [255, 210, 30],
    [255, 88, 85],
    [28, 218, 195],
    [103, 81, 140],
]


def sheet(number, meta, layers, kept, removed, *, radial=False):
    w = 600
    h = round(w * layers[0].shape[0] / layers[0].shape[1])
    image = Image.new("RGB", (3 * w + 96, 2 * h + 288), "#f3f6f8")
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size=22, bold=False, color="#142b3c"):
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        draw.text((x, y), text, fill=color, font=ImageFont.truetype(name, size))

    label(
        30,
        18,
        f"CURVE   /   B1     •     {number:02d}     {meta['view'].upper()}     {meta['weather']}",
        30,
        True,
    )
    label(30, 63, meta["id"], 20)
    label(
        1260,
        28,
        f"Stop line   {kept[3]:,} px    /    Road symbol   {kept[4]:,} px",
        21,
        True,
    )
    label(1260, 64, f"{removed:,} marking pixels outside valid depth", 20)
    names = (
        "Camera RGB",
        "MORAI Semantic",
        "B0   /   40 m training labels",
        "B1   /   5 classes before range filter",
        "B1   /   30 m radius · training"
        if radial
        else "B1   /   30 m training labels",
        "B1   /   30 m radius · evaluation"
        if radial
        else "B1   /   30 m evaluation labels",
    )
    for i, (title, arr) in enumerate(zip(names, layers)):
        x = 30 + (i % 3) * (w + 18)
        y = 111 + (i // 3) * (h + 62)
        label(x, y, title, 23, True)
        image.paste(
            Image.fromarray(cv2.resize(arr, (w, h), interpolation=cv2.INTER_AREA)),
            (x, y + 36),
        )
    y = 2 * h + 225
    for x, k, name in zip(
        [30, 310, 555, 835, 1084, 1395],
        [0, 1, 2, 3, 4, 255],
        [
            "Background",
            "White lane",
            "Yellow lane",
            "Stop line",
            "Road symbol",
            "Ignored (no loss / score)",
        ],
    ):
        draw.rectangle((x, y, x + 29, y + 29), fill=tuple(COLORS[k]), outline="#8a95a2")
        label(x + 40, y, name, 21)
    return image


def comparison(folder, weather, examples):
    """Matched two-camera inspection at native resolution, with no label smoothing."""
    canvas = Image.new("RGB", (2000, 1260), "#f3f6f8")
    pen = ImageDraw.Draw(canvas)

    def title(x, y, text, size=26, color="#172e44"):
        pen.text(
            (x, y),
            text,
            fill=color,
            font=ImageFont.truetype("DejaVuSans-Bold.ttf", size),
        )

    title(20, 16, f"B1   /   {weather}     •     Side camera training masks", 31)
    for i, name in enumerate(
        (
            "Camera RGB",
            "Before   /   Front-axis depth",
            "After   /   Vehicle radius 30 m",
        )
    ):
        title(20 + 660 * i, 80, name)
    for j, (number, view, rgb, old, new, stats) in enumerate(examples):
        y = 126 + j * 537
        for i, arr in enumerate((rgb, COLORS[old], COLORS[new])):
            check(arr.shape == (480, 640, 3), "side image resolution")
            canvas.paste(Image.fromarray(arr), (20 + i * 660, y))
        title(20, y + 488, f"{number:02}   /   {view.upper()}", 22)
        title(
            680,
            y + 488,
            f"Excluded within 10 m: {stats['near_missed']:,} px",
            22,
            "#81568f",
        )
        title(
            1340,
            y + 488,
            f"Restored: {stats['restored']:,} px    Removed: {stats['removed']:,} px",
            22,
            "#006659",
        )
    for i, (k, name) in enumerate(
        zip(
            (0, 1, 2, 3, 4, 255),
            (
                "Background",
                "White lane",
                "Yellow lane",
                "Stop line",
                "Road symbol",
                "Ignore",
            ),
        )
    ):
        x = 20 + 330 * i
        pen.rectangle((x, 1210, x + 30, 1240), fill=tuple(COLORS[k]), outline="#778899")
        title(x + 44, 1210, name, 23)
    canvas.save(folder / f"side_comparison_{weather.lower()}.png")


def main(args):
    study = Study(args)
    if args.radius_root:
        check(
            read(args.radius_root / "protocol.json")["side_rule"] == RULE,
            "mask version",
        )
    recipe = (SideRecipe if args.radius_root else Recipe)(study.source / "recipe")
    examples = {}
    pilot = read(args.work / "pilot.json")
    source = study.rows("B0")
    rows = [source[item["index"]] for item in pilot]
    gallery = args.work / "preview"
    gallery.mkdir(exist_ok=True)
    results = []
    for i, (r, sb, db, rgb, mb) in enumerate(stream(args, rows, rgb=True, masks=True)):
        check(r["id"] == pilot[i]["id"], "pilot order")
        depth, sem = decode(db), decode(sb)
        ids = recipe.semantic(sem)
        train, ev = targets(ids, recipe.inside(depth, r["view"]))
        evaluation = np.where(ev, train, 255).astype("u1")
        with zipfile.ZipFile(study.source / r["shard"]) as arc:
            old = arc.read(r["member"] + ".target.png")
        check(hashlib.sha256(old).hexdigest() == r["target40_sha"], r["id"])
        old = decode(old)
        expected = np.where(
            Recipe.inside(recipe, depth, r["view"], 40), control(ids), 255
        )
        check(np.array_equal(expected, old), ("old40", r["id"]))
        check(np.array_equal(decode(mb) > 0, letterbox(np.ones_like(ids)) > 0), r["id"])
        filename = f"{r['index'] // 128 * 128:05}.y.npy"
        legacy = np.load(study.cache / "cache/B0" / filename, mmap_mode="r")[
            r["index"] % 128
        ]
        radial = bool(args.radius_root and r["view"] != "front")
        if radial:
            previous, circle, stats = compare(recipe, r["view"], depth, ids)
            before, _ = targets(ids, previous)
            planes = grid_planes(before, previous, legacy)
            grid = letterbox(train, 255)
            planes[0] = np.where(grid == 255, 0, grid)
            planes[1] = grid != 255
            planes[2] = letterbox(circle.astype("u1"))
            if i + 1 in (15, 18, 33, 36):
                examples.setdefault(pilot[i]["weather"], []).append(
                    (
                        i + 1,
                        r["view"],
                        cv2.cvtColor(decode(rgb), cv2.COLOR_BGR2RGB),
                        before,
                        train,
                        stats,
                    )
                )
        else:
            planes = grid_planes(train, ev, legacy)
        if args.radius_root:
            idx = r["index"]
            with zipfile.ZipFile(
                args.radius_root / "B0" / f"{idx // 128 * 128:05}.zip"
            ) as z:
                stem = f"{idx % 128:03}"
                check(
                    np.array_equal(train, decode(z.read(stem + ".train.png"))),
                    "stored target",
                )
                check(
                    np.array_equal(ev, decode(z.read(stem + ".eval_valid.png")) > 0),
                    "stored evaluation",
                )
                check(
                    np.array_equal(planes, grid_from_bytes(z.read(stem + ".grid.z"))),
                    "stored grid",
                )
        if i in (0, 1, 12, 15, 18):
            np.save(gallery / f"{i + 1:02}.planes.npy", planes)
        kept = np.bincount(train.ravel(), minlength=256)[:5].tolist()
        removed = int(np.count_nonzero((ids > 0) & (ids < 5) & ~ev))
        layers = (
            cv2.cvtColor(decode(rgb), cv2.COLOR_BGR2RGB),
            cv2.cvtColor(sem, cv2.COLOR_BGR2RGB),
            COLORS[old],
            COLORS[ids],
            COLORS[train],
            COLORS[evaluation],
        )
        frame = sheet(i + 1, pilot[i], layers, kept, removed, radial=radial)
        frame.save(gallery / f"{i + 1:02}.png")
        results.append(dict(**pilot[i], kept=kept, ignored_markings=removed))
    check(len(results) == 36 and all(m["count"] > 0 for m in results), "pilot coverage")
    for weather, pair in examples.items():
        check([p[1] for p in pair] == ["left", "right"], "camera pair")
        comparison(args.work, weather, pair)
    (gallery / "verified.json").write_text(json.dumps(results, indent=2) + "\n")
    print("Verified", len(results), "native and training grids")


if __name__ == "__main__":
    parser = options()
    parser.add_argument("--radius-root", type=Path)
    main(parser.parse_args())
