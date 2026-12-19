"""Check the serialized predictor, sealed review orders and paired point estimates."""

import csv
from collections import defaultdict

import numpy as np
from archive import check
from blind import digest_ids
from dataset import archived_labels, csv_out
from iou_cv import cli
from pool22 import config
from predict22 import predict
from review_policy import BUDGETS
from score22 import verify


def read_table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify_deltas(report):
    metrics = {}
    for row in read_table(report / "budgets.csv"):
        key = (row["panel"], row["model"], "hits" + row["pct"])
        metrics[key] = float(row["hits"]) / (4 if row["panel"] == "FIXED" else 1)
    for row in read_table(report / "performance.csv"):
        metrics[row["panel"], row["model"], "mae"] = float(row["mae"])
        check(int(row["defined"]) == int(row["under25_n"]) + int(row["rest_n"]), row)
    for row in read_table(report / "paired.csv"):
        p, k = row["panel"], row["metric"]
        expected = metrics[p, row["model"], k] - metrics[p, row["reference"], k]
        check(abs(expected - float(row["delta"])) < 1e-8, row)


def validate(source, work, args):
    cfg = config()
    root, r = args.out, args.report
    groups = verify(source, args)
    verify_deltas(r)
    rows = []
    categories = defaultdict(lambda: np.zeros(6, dtype=int))
    for (m, role), group in groups.items():
        f = root / m
        for profile, review, policy in [
            ("base", "base", "optimized"),
            (cfg["profile"], cfg["profile"], cfg["policy"]),
            ("selected", "base", "gate"),
        ]:
            z = predict(f / f"{role}.npz", root, r, m, profile, policy, cfg["budget"], review)
            key = review + "__" + policy
            record = group[key]
            digest = digest_ids(z["ids"][z["order"]])
            check(digest == record["order_sha256"], key)
            check(digest_ids(z["ids"][z["selected"]]) == record["top20_sha256"], key)
            with np.load(f / f"{role}-{profile}-moments.npz") as moments:
                expected = moments["mean"][:, 0].clip(0, 1)
                np.testing.assert_allclose(z["mu"], expected, atol=1e-10, rtol=0)
                check(np.all((z["lower"] <= z["mu"]) & (z["mu"] <= z["upper"])), key)
            rows.append(
                dict(
                    parent=m,
                    role=role,
                    iou=profile,
                    review=key,
                    n=len(expected),
                    max_abs_delta=np.max(abs(z["mu"] - expected)),
                    order_sha256=digest,
                )
            )
        if role == "fixed_test":
            continue
        y, _, flags = archived_labels(source, m, role, int(record["n"]))
        for key in group:
            if not key.startswith(("base__", "selected__")):
                continue
            with np.load(f / f"{role}-{key}.npz") as z:
                order = z["order"]
            for pct in BUDGETS:
                ix = order[: len(y) * pct // 100]
                low = y[ix, 0] < 0.25
                undefined = ~np.isfinite(y[ix, 0])
                truth = flags["critical"][ix]
                parts = [truth, ~truth & undefined, ~truth & low, ~truth & ~(low | undefined)]
                check(np.all(np.sum(parts, axis=0) == 1), key)
                totals = np.array([len(ix), *(a.sum() for a in parts), (truth & low).sum()])
                for panel in [role, "CUM"] if role != "TN" else [role]:
                    categories[panel, key, pct] += totals
        print("Verified", m, flush=True)
    csv_out(r / "reload.csv", rows)
    cols = ("reviewed", "hits", "miss_undefined", "miss_under25", "miss_rest", "hits_under25")
    csv_out(
        r / "composition.csv",
        [
            dict(panel=p, model=k, pct=b, **dict(zip(cols, a, strict=True)))
            for (p, k, b), a in categories.items()
        ],
    )


if __name__ == "__main__":
    validate(*cli(__doc__))
