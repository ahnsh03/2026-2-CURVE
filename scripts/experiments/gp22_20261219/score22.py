"""Read the evaluation labels only after checking every sealed order for all parents."""

import csv
from collections import defaultdict

import numpy as np
from archive import check, read, sha
from blind import digest_ids
from dataset import csv_out
from evaluate_locked import join, metrics, unpack
from iou_cv import cli
from lock22 import frozen, plan
from paired_sessions import REPEATS, resample
from review_policy import BUDGETS
from sources import EVAL, FOUR

PAIRS = [
    ("selected__transfer", "selected__original"),
    ("selected__transfer", "selected__optimized"),
    ("selected__optimized", "base__iou"),
    ("selected__optimized", "selected__spatial"),
    ("base__optimized", "base__gate"),
    ("base__transfer", "base__original"),
    ("balanced__original", "base__original"),
    ("stress__original", "base__original"),
    ("selected__gate", "base__gate"),
    ("selected__gate", "base__original"),
    ("selected__original", "base__original"),
    ("selected__iou", "base__iou"),
    ("selected__optimized", "base__original"),
    ("selected__optimized", "selected__original"),
    ("selected__optimized", "selected__iou"),
    ("selected__optimized", "selected__gate"),
    ("selected__optimized", "base__optimized"),
    ("selected__optimized", "base__transfer"),
    ("selected__optimized", "match_random__optimized"),
    ("selected__gate", "selected__original"),
    ("selected__gate", "selected__iou"),
    ("selected__iou", "selected__original"),
    ("base__optimized", "base__original"),
    ("base__gate", "base__original"),
    ("base__iou", "base__original"),
    ("base__gate", "base__iou"),
    ("base__prior", "base__original"),
    ("base__optimized", "base__iou"),
    ("real__original", "base__original"),
    ("mixed__original", "base__original"),
    ("fixed1400__original", "base__original"),
    ("match_random__original", "base__original"),
    ("selected__original", "match_random__original"),
    ("selected__prior", "selected__original"),
    ("selected__conservative", "selected__original"),
    ("selected__equal", "selected__original"),
]
KEYS = sorted({v for pair in PAIRS for v in pair})


def verify(source, args):
    r = args.report
    seal = read(r / "seal.json")
    check(
        seal["sources"] == frozen(r)
        and seal["protocol"] == source.digest
        and seal["tn"] == sha(source.tn_cfg),
        r,
    )
    check(
        read(r / "variants.json") == plan(r)
        and seal["lists"] == sha(r / "lists.csv")
        and seal["membership"] == sha(r / "membership.csv"),
        r,
    )
    for f, digest in seal["files"].items():
        check(sha(args.out / f) == digest, f)
    groups = defaultdict(dict)
    with (r / "lists.csv").open() as stream:
        for row in csv.DictReader(stream):
            groups[row["parent"], row["role"]][row["model"]] = row
    variants = read(r / "variants.json")
    check(set(groups) == {(m, k) for m in FOUR for k in (EVAL[m], "fixed_test")}, "missing role")
    for (m, role), group in groups.items():
        check(set(group) == set(variants), m)
        ids = np.array([v["id"] for v in source.rows(role)])
        root = args.out / m
        with np.load(root / f"{role}.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids)
            check(str(z["parent"]) == source.verify(m)["parent"], m)
        tags = {}
        for name, row in group.items():
            profile = variants[name]["profile"]
            check(tags.setdefault(profile, row["moments"]) == row["moments"], name)
            with np.load(root / f"{role}-{name}.npz") as z:
                order = z["order"]
            np.testing.assert_array_equal(np.sort(order), np.arange(len(ids)))
            check(
                row["order_sha256"] == digest_ids(ids[order])
                and row["top20_sha256"] == digest_ids(ids[order[: len(ids) // 5]]),
                name,
            )
    return groups


def intervals(panel, draws, rows):
    for model, ref in PAIRS:
        a, b = draws[model], draws[ref]
        delta = a[:, 0] / a[:, 1] - b[:, 0] / b[:, 1]
        values = [("mae", delta)]
        values.extend((f"hits{p}", a[:, j + 2] - b[:, j + 2]) for j, p in enumerate(BUDGETS))
        for key, v in values:
            lo, hi = np.quantile(v[1:], [0.025, 0.975])
            rows.append(
                dict(
                    panel=panel,
                    model=model,
                    reference=ref,
                    metric=key,
                    delta=v[0],
                    lo=lo,
                    hi=hi,
                    draws=REPEATS,
                )
            )


def bootstrap(data, r):
    draws, rows = {}, []
    for i, (key, (d, out)) in enumerate(data.items()):
        fixed = key.startswith("fixed_")
        if fixed:
            np.testing.assert_array_equal(d["session"], data["fixed_B0"][0]["session"])
        draws[key] = resample(d, out, KEYS, 20261220 if fixed else 20261221 + i)
        intervals(key, draws[key], rows)
        print(key, "paired draws", flush=True)
    for key, parts in parents():
        block = {k: sum(draws[n][k] for n in parts) for k in KEYS}
        if key == "FIXED":
            for a in block.values():
                a[:, 2:] /= len(parts)
        intervals(key, block, rows)
    csv_out(r / "paired.csv", rows)


def parents():
    return [("CUM", ("R1", "R2", "R3")), ("FIXED", ["fixed_" + m for m in FOUR])]


def describe(data, r):
    extended = data.copy()
    for name, parts in parents():
        extended[name] = (
            join([data[n][0] for n in parts]),
            {k: join([data[n][1][k] for n in parts]) for k in data[parts[0]][1]},
        )
    perf, budgets, sub, exchange = [], [], [], []
    for name, (d, out) in extended.items():
        truth = d["critical"]
        y = d["y"][:, 0]
        mask = np.ones(len(y), bool)
        low = y < 0.25
        for key, z in out.items():
            label = dict(panel=name, model=key)
            measure = metrics(d, z, mask, 20)
            for title, a in [("zero", y == 0), ("under25", low), ("rest", y >= 0.25)]:
                measure[title + "_n"] = a.sum()
                measure[title + "_mae"] = abs(y[a] - z["mu"][a]).mean() if a.any() else ""
            perf.append(dict(**label, **measure))
            for pct in BUDGETS:
                selected = z["pos"] < z["size"] * pct // 100
                hits = (selected & truth).sum()
                budgets.append(
                    dict(
                        **label,
                        pct=pct,
                        reviewed=selected.sum(),
                        hits=hits,
                        precision=hits / selected.sum(),
                        recall=hits / truth.sum(),
                    )
                )
            if name in ("CUM", "TN", "FIXED") and key.split("__")[0] in ("base", "selected"):
                for by in ("period", "group", "weather", "case"):
                    for value in np.unique(d[by]):
                        a = d[by] == value
                        sub.append(dict(**label, by=by, value=value, **metrics(d, z, a, 20)))
        for k, ref in PAIRS:
            a, b = [out[v]["pos"] < out[v]["size"] // 5 for v in (k, ref)]
            exchange.append(
                dict(
                    panel=name,
                    model=k,
                    reference=ref,
                    common=(a & b).sum(),
                    gain=(a & ~b & truth).sum(),
                    loss=(b & ~a & truth).sum(),
                )
            )
        print(name, "scored", flush=True)
    csv_out(r / "performance.csv", perf)
    csv_out(r / "budgets.csv", budgets)
    csv_out(r / "subgroups.csv", sub)
    csv_out(r / "exchange.csv", exchange)


def evaluate(source, work, args):
    groups = verify(source, args)
    print("Every rank and model verified before GT access", flush=True)
    data = {}
    for (m, role), group in groups.items():
        k = role if role != "fixed_test" else "fixed_" + m
        data[k] = unpack(source, args.out, m, role, group)
    describe(data, args.report)
    bootstrap(data, args.report)


if __name__ == "__main__":
    evaluate(*cli(__doc__))
