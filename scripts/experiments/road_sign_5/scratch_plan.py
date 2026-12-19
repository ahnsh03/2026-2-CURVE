"""Freeze leakage checks, exact hourly quotas and the complete scratch training order."""

import argparse
from collections import Counter, defaultdict, deque
import csv
import json
from itertools import combinations
from pathlib import Path
import random

import numpy as np

from prepare import BATCH, SEED, WEATHER, check, digest

EPOCHS = 14
DRAWS = 288
PER_EPOCH = 72 * DRAWS
STEPS = PER_EPOCH // BATCH
TOTAL = EPOCHS * STEPS
TRAIN = "train_candidates"
DEV = ("dev_road", "dev_environment")
TEST = ("test_road", "test_environment")


def distance(a, b):
    """Exact check using x-sorted strips. Only pairs within 30 m can violate the split."""
    x, y = np.array(sorted((float(r["x"]), float(r["y"])) for r in a)).T
    u, v = np.array([(float(r["x"]), float(r["y"])) for r in b]).T
    check(all(np.isfinite(t).all() for t in (x, y, u, v)), "nonfinite coordinates")
    for i, j, p, q in zip(x.searchsorted(u - 30), x.searchsorted(u + 30, side="right"), u, v):
        if i < j and ((x[i:j] - p) ** 2 + (y[i:j] - q) ** 2).min() <= 900:
            raise ValueError(f"geographic overlap near {p}, {q}")


def verify_splits(groups):
    for key in ("session", "road", "pixel", "rgb"):
        ids = {role: {r[key] for r in group} for role, group in groups.items()}
        for a, b in combinations(ids, 2):
            check(ids[a].isdisjoint(ids[b]), (key, a, b))
        if key in ("pixel", "rgb"):
            check(all(len(ids[k]) == len(groups[k]) for k in ids), key)
    for a, b in combinations(groups.values(), 2):
        distance(a, b)


def interleave(streams, rng):
    rng.shuffle(streams)
    while streams:
        for s in streams:
            yield s.popleft()
        streams = [s for s in streams if s]


def cycle(rows, ids, rng):
    roads = defaultdict(lambda: defaultdict(list))
    for i in ids:
        r = rows[i]
        roads[r["road"]][r["session"]].append(i)
    streams = []
    for sessions in roads.values():
        for seq in sessions.values():
            rng.shuffle(seq)
        streams.append(deque(interleave([deque(seq) for seq in sessions.values()], rng)))
    return list(interleave(streams, rng))


def schedule(rows, alloc):
    rng = random.Random(SEED)
    cells = defaultdict(list)
    for i, r in enumerate(rows):
        check(i == r["idx"], "cache order")
        cells[r["cell"]].append(i)
    check(set(cells) == set(alloc) == set(range(144)), "missing weather/hour")
    orders = [[] for _ in range(EPOCHS)]
    for c, ids in sorted(cells.items()):
        a = alloc[c]
        cycle_ids = cycle(rows, ids, rng)
        size = len(ids)
        check(size == int(a["unique_candidates"]), c)
        check(sum(rows[i]["px"] >= 100 for i in ids) == int(a["known_ge100"]), c)
        start = 0
        for epoch, order in enumerate(orders, 1):
            n = int(a[f"epoch_{epoch:02d}"])
            check(0 <= n <= size, (c, epoch))
            order.extend(cycle_ids[j % size] for j in range(start, start + n))
            start += n
        check(start == int(a["planned_exposures"]) and start >= size, c)
    for order in orders:
        check(len(set(order)) == len(order) == PER_EPOCH, "within-epoch duplicates")
        check(
            Counter(rows[i]["cell"] // 2 for i in order) == dict.fromkeys(range(72), DRAWS), "balance"
        )
        rng.shuffle(order)
    counts = Counter(i for order in orders for i in order)
    check(len(counts) == len(rows), "missing samples")
    return np.asarray(orders, dtype=np.int32), dict(sorted(Counter(counts.values()).items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("allocation", type=Path)
    a = parser.parse_args()
    p = a.plan
    with a.allocation.open(encoding="utf-8-sig") as f:
        alloc = {WEATHER.index(r["weather"]) * 24 + int(r["hour"]): r for r in csv.DictReader(f)}
    groups = defaultdict(list)
    with (p / "pairs.jsonl").open() as f:
        for r in map(json.loads, f):
            groups[r["role"]].append(r)
    check(set(groups) == {TRAIN, *DEV, *TEST}, "unexpected roles")
    verify_splits(groups)
    train = groups[TRAIN]
    order, freq = schedule(train, alloc)
    np.save(p / "order.npy", order, allow_pickle=False)
    for role, rows in groups.items():
        np.save(p / (role + ".npy"), np.asarray([(r["cell"], r["px"]) for r in rows], dtype=np.int32))
    exposure = int((np.asarray([r["px"] for r in train])[order] >= 100).sum())
    meta = dict(
        seed=SEED,
        epochs=EPOCHS,
        batch=BATCH,
        steps=TOTAL,
        coverage=len(train),
        frequencies=freq,
        ge100=exposure,
        ge100_per_batch=exposure / TOTAL,
        allocation=digest(a.allocation),
        pairs=digest(p / "pairs.jsonl"),
        sha256={name: digest(p / name) for name in ["order.npy"] + [s + ".npy" for s in groups]},
    )
    (p / "schedule.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
