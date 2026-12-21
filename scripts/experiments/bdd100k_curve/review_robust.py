"""Summaries of paired differences over calibration-set changes, not independent tests."""

import time
from collections import defaultdict

import numpy as np
from bddio import check, readrows, rows, seal, verify
from context_plan import J
from review_blocks import FOLDS, REPEAT, V
from review_guard import W
from review_plan import SIZES


def dist(values):
    v = np.array(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return dict(
            n=0, mean=np.nan, p05=np.nan, median=np.nan, p95=np.nan, positive=np.nan
        )
    return dict(
        n=len(v),
        mean=v.mean(),
        p05=np.quantile(v, 0.05),
        median=np.median(v),
        p95=np.quantile(v, 0.95),
        positive=(v > 0).mean(),
    )


def stats(bucket, keys):
    return [
        dict(zip(keys, k), **dist(values))
        for k, values in bucket.items()
        if np.isfinite(values).any()
    ]


def summarize():
    blocks = verify(V / "blocks.done")
    verify(W / "repeat.done")
    verify(J / "repeat.done")
    check(len(blocks["sha256"]) == FOLDS * REPEAT + 1, "block count")
    if (V / "summary.done").exists():
        verify(V / "summary.done")
        return
    main = defaultdict(list)
    interval = defaultdict(list)
    gate = defaultdict(list)
    latent = defaultdict(list)
    differences = defaultdict(list)

    def compare(src, model, a, b, col):
        differences[model, a, b, col].append(float(src[a][col]) - float(src[b][col]))

    for i in range(FOLDS * REPEAT):
        rec = []
        for base, ext, store, fields in [
            (V, "csv", main, ("precision", "mae", "recall", "empty")),
            (W, "csv", gate, ("precision", "recall", "miss_recall", "blank")),
            (J, "csv", latent, ("precision", "mae", "miss_recall", "high_hits")),
            (V, "interval", interval, ("coverage", "low_coverage", "width")),
        ]:
            src = base / "rotations" / f"{i:03d}"
            verify(src.with_suffix(".done"))
            table = defaultdict(dict)
            for row in readrows(src.with_suffix("." + ext)):
                det, seed = row["detector"], int(row["seed"])
                name = row["method"]
                if "acquisition" in row and (
                    row["acquisition"] != "random" or row["labels"] != "1400"
                ):
                    name += f"_{row['acquisition']}_{row['labels']}"
                check(name not in table[det, seed], "duplicate result")
                table[det, seed][name] = row
                for col in fields:
                    store[det, name, col].append(float(row[col]))
            check(len(table) == 6, "matched cells")
            rec.append(table)
        for (m, seed), group in rec[0].items():
            guards = rec[1][m, seed]
            ctx = rec[2][m, seed]
            group.update(guards)
            group.update(ctx)
            for a, b in [
                ("gp18_event", "gp11"),
                ("gp18_event", "confidence"),
                ("gp18_event", "gp11_event"),
                ("gp18_event", "logit18"),
                ("gp24_event", "gp18_event"),
                ("gp11_lcb", "gp11"),
                ("gp11", "confidence"),
                ("gp30_event", "gp18_event"),
                ("gp23", "gp11"),
                ("logit30", "logit18"),
                ("confidence_mass90", "confidence"),
                ("gp18_event_mass90", "gp18_event"),
                ("gp18_event_mass90", "confidence_mass90"),
            ]:
                compare(group, m, a, b, "precision")
            for a, b in [("gp23", "gp11"), ("gp11", "isotonic"), ("gp24", "gp11")]:
                compare(group, m, a, b, "mae")
            for n in SIZES:
                for name, col in [("gp11", "mae"), ("gp18_event", "precision")]:
                    random = name if n == 1400 else f"{name}_random_{n}"
                    compare(group, m, f"{name}_variance_{n}", random, col)
    files = []
    for base, store, file in [
        (V, main, "summary"),
        (V, interval, "coverage"),
        (W, gate, "sensitivity"),
        (J, latent, "sensitivity"),
        (V, differences, "paired"),
    ]:
        file = base / (file + ".csv")
        keys = (
            ("detector", "a", "b", "metric")
            if store is differences
            else ("detector", "method", "metric")
        )
        rows(file, stats(store, keys))
        files.append(file)
    seal(
        V / "summary.done",
        files + [V / "blocks.done", J / "repeat.done", W / "repeat.done"],
        unix=time.time(),
    )


if __name__ == "__main__":
    summarize()
