"""Post-hoc trade-offs among already locked lists. No new predictor, cutoff or ranking."""

import argparse
from pathlib import Path

import numpy as np
from assess import NBOOT
from blind import verify
from dataset import archived_labels, csv_out
from sources import EVAL, FOUR, setup

KEYS = ("base25", "single", "soft_rgb", "drop_P", "drop_LR", "hits_extra", "append")
RATES = (5, 10, 20)


def counts(w, order, flags, rates=RATES):
    """Critical hits in the weighted prefixes via cumulative counts with fractional last item."""
    line = w[:, order]
    total = line.sum(1)
    c = np.cumsum(line, axis=1, dtype=np.int32)
    values = []
    event = flags[order]
    cc = np.cumsum(line * event, axis=1, dtype=np.int32)
    row = np.arange(len(line))
    for pct in rates:
        cut = total * pct / 100
        last = np.argmax(c >= cut[:, None], axis=1)
        hits = cc[row, last] - (c[row, last] - cut) * event[last]
        values.append(hits * (len(order) / total))
    return np.column_stack(values)


def check_round(source, work, m, rng):
    role = EVAL[m]
    ss = np.array([d["session"] for d in source.rows(role)])
    sessions, inv = np.unique(ss, return_inverse=True)
    y, _, flags = archived_labels(source, m, role, len(ss))
    valid = np.isfinite(y[:, 0])
    crit = flags["critical"]
    all_mu = []
    orders = []
    for key in KEYS:
        with np.load(work / "reviews" / role / (key + ".npz")) as z:
            orders.append(z["order"])
            all_mu.append(z["mu"])
    err = abs(np.column_stack(all_mu)[valid] - y[valid, :1])

    def samples(w):
        event = np.stack([counts(w, order, crit) for order in orders], axis=1)
        fp = np.stack([counts(w, order, flags["near_fp"], rates=(20,)) for order in orders], axis=1)
        mae = w[:, valid].astype(float) @ err / w[:, valid].sum(1)[:, None]
        return np.concatenate((event, fp, (mae * valid.sum())[:, :, None]), axis=2)

    out = [samples(np.ones((1, len(ss)), dtype=np.int16))]
    for i in range(0, NBOOT, 20):
        draws = rng.integers(len(sessions), size=(min(20, NBOOT - i), len(sessions)))
        weights = np.stack([np.bincount(x, minlength=len(sessions))[inv] for x in draws]).astype(
            np.int16
        )
        out.append(samples(weights))
    return np.concatenate(out), int(valid.sum())


def analyze(source, work, report):
    for m in FOUR:
        verify(source, work, m)
    rng = np.random.default_rng(20261219)
    samples = [check_round(source, work, m, rng) for m in FOUR]
    table = []
    for role, values in [("CUM", samples[:3]), ("TN", samples[3:])]:
        a = sum(pred for pred, _ in values)
        n = sum(n for _, n in values)
        a[:, :, -1] /= n
        for ref in (0, 1):
            for j, key in enumerate(KEYS):
                if ref == j:
                    continue
                for i, metric in enumerate(
                    ("critical_5", "critical_10", "critical_20", "near_fp_20", "MAE")
                ):
                    delta = a[:, j, i] - a[:, ref, i]
                    low, high = np.quantile(delta[1:], [0.025, 0.975])
                    table.append(
                        dict(
                            round=role,
                            model=key,
                            reference=KEYS[ref],
                            metric=metric,
                            value=a[0, j, i],
                            reference_value=a[0, ref, i],
                            delta=delta[0],
                            p025=low,
                            p975=high,
                        )
                    )
    csv_out(report / "budget_intervals.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    source, work, args = setup(parser)
    analyze(source, work, args.report)
