"""Paired session draws with ranking and budget boundaries recomputed on each draw."""

import numpy as np
from archive import check
from dataset import csv_out
from evaluate_locked import panels
from iou_cv import cli
from review_policy import BUDGETS
from sources import FOUR

REPEATS = 2000
PAIRS = [
    ("stage1", "with_NF"),
    ("stage1", "single"),
    ("stage2", "stage1"),
    ("stage2", "with_NF"),
    ("stage3", "stage2"),
    ("stage3", "single"),
    ("stage3", "with_NF"),
    ("stage3", "old28"),
    ("stage3", "append"),
    ("stage3", "base25"),
    ("stage3", "iou_only"),
    ("stage3", "spatial_only"),
    ("stage3", "cv_single"),
    ("stage3", "cv_first"),
    ("stage3", "drop_LR"),
    ("stage3", "soft_rgb"),
    ("stage3", "no_nf"),
    ("stage3", "only_d"),
    ("stage3", "md"),
    ("stage3", "area"),
    ("stage3", "hp2_policy"),
    ("stage3", "hp3_policy"),
    ("stage3", "restore_weights"),
    ("stage3", "no_uncertainty"),
    ("stage3", "restore_gate"),
    ("stage3", "with_NF_policy"),
    ("with_NF_policy", "with_NF"),
    ("threshold", "stage2"),
    ("threshold", "stage3"),
    ("threshold", "iou_only"),
    ("threshold", "with_NF"),
    ("iou_only", "with_NF"),
    ("iou_only", "stage2"),
    ("threshold", "append"),
    ("with_NF", "old28"),
    ("with_NF", "single"),
    ("with_NF", "append"),
    ("multi", "with_NF"),
    ("single_policy", "single"),
    ("cv_first", "with_NF"),
]


def yield_at_budget(weights, order, critical):
    # Preserve exact review fraction even for a partly included copy of the last frame.
    n = len(order)
    total = weights.sum(1)
    quotas = total[:, None] * (np.asarray(BUDGETS) * 0.01)
    stop = min(n, n // 3 + 1)
    while True:
        w = weights[:, order[:stop]]
        cumulative = w.cumsum(1, dtype=np.int32)
        if np.all(cumulative[:, -1] >= quotas[:, -1]):
            break
        check(stop < n, "quota")
        stop = min(n, stop * 2)
    end = np.array([np.searchsorted(row, k, side="left") for row, k in zip(cumulative, quotas)])
    flags = critical[order[:stop]]
    hits = (w * flags).cumsum(1, dtype=np.int32)
    surplus = np.take_along_axis(cumulative, end, axis=1) - quotas
    exact = np.take_along_axis(hits, end, axis=1) - surplus * flags[end]
    return exact * (n / total[:, None])


def resample(d, out, names, seed):
    ids, inv = np.unique(d["session"], return_inverse=True)
    n = len(ids)
    draws = (
        np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=REPEATS).astype(np.int16)
    )
    draws = np.vstack((np.ones(n, dtype=np.int16), draws))
    y = d["y"][:, 0]
    valid = np.isfinite(y)
    denom = draws @ np.bincount(inv[valid], minlength=n).astype(float)
    result = {}
    for key in names:
        err = abs(out[key]["mu"][valid] - y[valid])
        sums = draws @ np.bincount(inv[valid], weights=err, minlength=n)
        order = out[key]["pos"].argsort()
        hits = np.concatenate(
            [yield_at_budget(b[:, inv], order, d["critical"]) for b in np.array_split(draws, 21)]
        )
        np.testing.assert_allclose(
            hits[0], [d["critical"][order[: len(y) * b // 100]].sum() for b in BUDGETS], atol=1e-8
        )
        result[key] = np.column_stack((sums, denom, hits))
    return result


def report(name, result, dest):
    for k, ref in PAIRS:
        if k not in result or ref not in result:
            continue
        a, b = result[k], result[ref]
        mae = a[:, 0] / a[:, 1] - b[:, 0] / b[:, 1]
        if k == "stage3" and ref in ("stage2", "iou_only", "spatial_only"):
            np.testing.assert_array_equal(mae, 0)
        for metric, deltas in [("mae", mae)] + [
            (f"found{pct}", a[:, j + 2] - b[:, j + 2]) for j, pct in enumerate(BUDGETS)
        ]:
            low, high = np.quantile(deltas[1:], [0.025, 0.975])
            dest.append(
                dict(
                    panel=name,
                    model=k,
                    reference=ref,
                    metric=metric,
                    delta=deltas[0],
                    low=low,
                    high=high,
                    draws=REPEATS,
                )
            )


def paired(source, work, args):
    data = panels(source, work, args)
    dest, parts = [], {}
    for i, (name, (d, out)) in enumerate(data.items()):
        fixed = name.startswith("fixed_")
        if fixed:
            np.testing.assert_array_equal(d["session"], data["fixed_B0"][0]["session"])
        names = sorted({k for pair in PAIRS for k in pair} & set(out))
        # Same 2,160 images for all four parents. Reuse the exact same session draws.
        block = resample(d, out, names, 20261220 if fixed else 20261221 + i)
        report(name, block, dest)
        parts[name] = block
        print(name, "complete", flush=True)
    for name, children in [("CUM", ("R1", "R2", "R3")), ("FIXED", ["fixed_" + m for m in FOUR])]:
        aggregate = {k: sum(parts[c][k] for c in children) for k in parts[children[0]]}
        if name == "FIXED":
            for v in aggregate.values():
                v[:, 2:] /= len(children)
        report(name, aggregate, dest)
    csv_out(args.report / "paired.csv", dest)


if __name__ == "__main__":
    paired(*cli(__doc__))
