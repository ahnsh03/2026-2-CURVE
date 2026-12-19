"""Deterministic development proposals and road-holdout sensitivity check."""

import argparse

from archive import PARENTS, read
from dataset import save_json
from designs import BLOCKS, expand
from search import prepare, search, summary, unique
from sources import setup


def take(board, predicate, count=1):
    return [r["spec"] for r in board if predicate(r)][:count]


def extend(board):
    simple = take(board, lambda r: r["passes"] == 1 and r["features"] <= 24, 2)
    paired = take(board, lambda r: r["passes"] == 2 and r["features"] <= 26, 1)
    anchors = ["base", *simple, *paired]
    for seed in anchors:
        cols = set(expand(seed))
        for key in (
            "band",
            "hood",
            "rim",
            "path",
            "pieces",
            "parts",
            "blobs",
            "row",
            "support",
            "noise",
            "breaks",
            "horizon",
            "far30",
            "upper",
            "R",
            "S",
            "prob",
            "amb",
            "H",
            "shape",
            "core",
            "P",
            "U",
            "M",
            "miss",
            "L",
            "NF",
            "D",
            "O",
            "classes",
            "sky",
            "side",
            "LR",
            "sideQ",
            "top",
            "Y",
            "vertQ",
            "tail",
            "native",
            "camera",
            "A",
            "conf",
            "bright",
            "weather",
            "err",
            "pout",
        ):
            if not cols.intersection(BLOCKS[key]):
                yield seed + " " + key
        for addition in (
            "band pieces row",
            "band hood parts",
            "band longest support",
            "pieces shape P",
            "Q prob M",
            "S H shape",
            "S H P",
            "S P U",
            "Q conf U shape",
            "S pieces parts",
            "Q prob band hood path pieces",
            "shape U classes",
            "S shape P M band support",
        ):
            if not cols.intersection(expand(addition)):
                yield seed + " " + addition
    for seed in simple:
        for v in ("flip", "light", "shift"):
            for addon in (
                v,
                v + "T",
                v + " " + v + "B",
                v + " " + v + "T",
                v + " " + v + "F",
                v + " " + v + "T " + v + "F",
                v + "Y",
                v + "LR",
            ):
                yield seed + " " + addon
        for pair in ("flip light", "flip shift", "shift light", "flip light shift"):
            yield seed + " " + pair
            yield seed + " " + " ".join(v + " " + v + "T" for v in pair.split())
    for seed in [*simple, *paired]:
        for b in seed.split():
            rest = [k for k in seed.split() if k != b]
            if rest:
                yield " ".join(rest)


def compact(board):
    # Explore deleting entire feature families and smaller variants of the leading blocks.
    replacements = {
        "base": ["camera native", "native", "oldlane", "rgb", "tone", "camera"],
        "L": ["lamp", "texture", "camera", "weather"],
        "camera": ["L", "scene", "tone"],
        "A": ["size", "count", "LR", "size far30"],
        "S": ["Q", "R", "prob", "sharp", "Q R"],
        "P": ["edge", "paint", "bright", "weakRGB", "paint edge", "edge weakRGB"],
        "H": ["weak", "conf", "amb", "prob"],
        "shape": ["core", "contour", "shape2"],
        "U": ["ridge", "gapRGB"],
        "classes": ["yellow", "stop"],
        "band": ["horizon", "far30"],
        "parts": ["noise"],
        "row": ["breaks"],
        "path": ["longest"],
        "M": ["miss", "tail"],
    }
    seeds = []
    for passes in (1, 2, 3):
        seeds.extend(
            take(board, lambda r: r["passes"] == passes and r["features"] <= 25, 2 if passes < 3 else 1)
        )
    seeds += take(board, lambda r: r["passes"] == 1 and r["features"] <= 12, 1)
    for seed in dict.fromkeys(seeds):
        for b in seed.split():
            rest = [k for k in seed.split() if k != b]
            if not rest:
                continue
            base = " ".join(rest)
            yield base
            for r in replacements.get(b, []):
                if not set(expand(base)).intersection(expand(r)):
                    yield base + " " + r
    for seed in seeds[:2]:
        for v in ("flip", "shift", "light"):
            for k in ("", "B", "T", "F"):
                yield seed + " " + v + k
            yield seed + " " + v + " " + v + "T"


def shortlist(board):
    specs = ["original", "base", "base NF", "base D"]
    for passes in (1, 2, 3, 4):
        for size in (12, 22, 40):
            specs += take(board, lambda r: r["passes"] == passes and r["features"] <= size, 6)
        for order in ("mae_gain_pct", "hit_gain_pct"):
            specs += take(
                sorted(board, key=lambda r: -r[order]),
                lambda r: r["passes"] == passes and min(r["hit_gain_pct"], r["mae_gain_pct"]) > 0,
                3,
            )
    return list(dict.fromkeys(specs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extend", "compact", "roads"))
    parser.add_argument("--workers", type=int, default=5)
    source, work, args = setup(parser)
    stages = {
        "extend": ("start", extend),
        "compact": ("extend", compact),
        "roads": ("compact", shortlist),
    }
    prior, propose = stages[args.stage]
    results = read(work / ("dev-" + prior + ".json"))
    board = summary(results)
    if args.stage == "roads":
        results = {}
    specs = list(unique(propose(board), results))
    save_json(work / ("proposals-" + args.stage + ".json"), specs)
    prepare(source, work, PARENTS, geometry=True, road=args.stage == "roads")
    search(specs, results, work, args.stage, args.workers)
