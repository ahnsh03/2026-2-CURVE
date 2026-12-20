"""Stratified, deterministic B0-only inspection. Do not select examples on test scores."""

from collections import defaultdict
import json
import numpy as np

from archive_input import Study, check, options, stream
from masks import Recipe, decode


def choose(study, recipe):
    groups = defaultdict(list)
    for r in study.rows("B0"):
        groups[r["session"], r["view"]].append(r)
    candidates = []
    for (session, view), rows in groups.items():
        for i in np.linspace(
            0, len(rows) - 1, 24 if view == "front" else 12, dtype=int
        ):
            candidates.append(rows[i])
    pools = defaultdict(list)
    for r, s, d, _ in stream(study.args, candidates):
        ids = recipe.semantic(decode(s))
        inside = recipe.inside(decode(d), r["view"])
        weather = "Foggy" if "foggy" in r["session"] else "Sunny"
        counts = np.bincount(ids[inside], minlength=5)
        far = np.bincount(ids[~inside], minlength=5)
        features = dict(
            stopline=counts[3],
            symbol=counts[4],
            far_symbol=far[4],
            far_stopline=far[3],
            lanes=counts[1] + counts[2],
            boundary=min(counts[1:5].sum(), far[1:5].sum()),
        )
        pools[weather, r["view"]].append((r, features))
    selected = []
    for key, group in pools.items():
        criteria = ["stopline", "symbol", "boundary"]
        if key[1] == "front":
            criteria = [
                "stopline",
                "symbol",
                "boundary",
                "far_stopline",
                "far_symbol",
                "lanes",
            ] * 2
        used = set()
        for k in criteria:
            pool = [
                x for x in group if x[0]["session"] not in used and x[1][k] > 0
            ] or group
            r, scores = max(pool, key=lambda item: item[1][k])
            group.remove((r, scores))
            used.add(r["session"])
            if len(used) == len({v[0]["session"] for v in group}):
                used.clear()
            selected.append(
                dict(
                    id=r["id"],
                    index=r["index"],
                    view=r["view"],
                    weather=key[0],
                    criterion=k,
                    count=int(scores[k]),
                )
            )
    check(len(selected) == len({s["id"] for s in selected}) == 36, "pilot IDs")
    return selected


if __name__ == "__main__":
    args = options().parse_args()
    study = Study(args)
    path = args.work / "pilot.json"
    selected = choose(study, Recipe(study.source / "recipe"))
    path.write_text(json.dumps(selected, indent=2) + "\n")
    print("Selected", len(selected), "examples")
