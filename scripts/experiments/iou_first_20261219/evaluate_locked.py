"""Evaluate immutable full rankings, including undefined-IoU frames in review budgets."""

import csv
from collections import defaultdict

import numpy as np
from archive import DOCS, check, read, sha
from blind import digest_ids
from dataset import archived_labels, csv_out
from iou_cv import cli
from lock_lists import PRIOR, inputs
from review_policy import BUDGETS
from scipy.stats import spearmanr
from sources import EVAL, FOUR


def verified(source, work, args):
    r, root = args.report, args.out
    seal = read(r / "seal.json")
    check(seal["inputs"] == inputs(source, work, r), "run identity")
    for key in ("recipes", "lists"):
        check(seal[key] == sha(r / ("recipes.json" if key == "recipes" else "lists.csv")), key)
    for f, checksum in seal["files"].items():
        check(sha(root / f) == checksum, f)
    with (r / "lists.csv").open() as stream:
        records = list(csv.DictReader(stream))
    groups = defaultdict(dict)
    all_keys = set(read(r / "recipes.json"))
    for row in records:
        m, name, key = (row[k] for k in ("parent", "role", "model"))
        groups[m, name][key] = row
    for m in FOUR:
        for name in (EVAL[m], "fixed_test"):
            rows = groups[m, name]
            missing = {"old28", "base25", "append"} if name == "fixed_test" else set()
            check(set(rows) == all_keys - missing, (m, name))
            ids = np.asarray([r["id"] for r in source.rows(name)])
            folder = root / m
            with np.load(folder / f"{name}.npz") as z:
                np.testing.assert_array_equal(z["ids"], ids)
            for key, row in rows.items():
                with np.load(folder / f"{name}-{key}.npz") as z:
                    order = z["order"]
                np.testing.assert_array_equal(np.sort(order), np.arange(len(ids)))
                check(digest_ids(ids[order]) == row["order_sha256"], key)
                check(digest_ids(ids[order[: len(ids) // 5]]) == row["top20_sha256"], key)
            check(
                len({rows[k]["moments"] for k in read(r / "policy.json")["variants"]}) == 1,
                "changed GP",
            )
    return groups


def unpack(source, root, m, name, records):
    folder = root / m
    rows = source.rows(name)
    session = np.array([r["session"] for r in rows])
    hour = np.asarray([int(r["hour"]) for r in rows])
    period = np.select(
        [(hour >= 8) & (hour <= 15), (hour <= 4) | (hour >= 19)],
        ["day", "night"],
        default="transition",
    )
    y, _, flags = archived_labels(source, m, name, len(rows))
    with np.load(folder / f"{name}.npz") as z:
        d = dict(
            y=y,
            session=session,
            period=period,
            **flags,
            case=z["case"],
            group=z["review_group"] if "review_group" in z else z["group"],
            road=np.array([r["road"] for r in rows]),
            weather=np.array([r["weather"] for r in rows]),
        )
    outputs = {}
    for k, row in records.items():
        with np.load(folder / f"{name}-{k}.npz") as z:
            order = z["order"]
        with np.load(folder / f"{name}-{row['moments']}-moments.npz") as z:
            pred = z["mean"]
            outputs[k] = dict(
                pos=order.argsort(),
                mu=pred[:, 0].clip(0, 1),
                spatial=pred[:, 1:],
                sd=z["sd"],
                width=z["sd"] * z["q"],
                size=np.full(len(rows), len(rows)),
            )
    return d, outputs


def join(rows):
    return {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}


def ratio(num, den):
    return num / den if den else ""


def metrics(d, o, mask, pct):
    y = d["y"][:, 0]
    val = mask & np.isfinite(y)
    err = o["mu"][val] - y[val]
    selected = mask & (o["pos"] < o["size"] * pct // 100)
    k = selected.sum()
    truth = d["critical"]
    hits = (selected & truth).sum()
    count = (mask & truth).sum()
    out = dict(
        n=mask.sum(),
        defined=val.sum(),
        reviewed=k,
        critical=count,
        found=hits,
        precision=ratio(hits, k),
        recall=ratio(hits, count),
        undefined_picked=(selected & ~val).sum(),
    )
    for key in ("near_fn", "near_fp", "off_fp", "far_error"):
        flag = d[key]
        total, got = (flag & mask).sum(), (flag & selected).sum()
        out.update({key + "_total": total, key + "_hits": got, key + "_recall": ratio(got, total)})

    def corr(a, b):
        return spearmanr(a, b).statistic if len(a) > 1 and np.ptp(a) > 0 and np.ptp(b) > 0 else ""

    out.update(
        mae=abs(err).mean() if len(err) else "",
        rmse=np.sqrt(np.mean(err**2)) if len(err) else "",
        bias=err.mean() if len(err) else "",
        rho=corr(o["mu"][val], y[val]),
        rho_sd_abs=corr(o["sd"][val], abs(err)),
        coverage90=(abs(err) <= o["width"][val]).mean() if len(err) else "",
        mean_sd=o["sd"][val].mean() if len(err) else "",
    )
    for i, key in enumerate(("near", "far", "off")):
        out[key + "_mae"] = abs(d["y"][mask, i + 1] - o["spatial"][mask, i]).mean()
    return out


def panels(source, work, args):
    groups = verified(source, work, args)
    print("Verified all lists. Opening evaluation labels.", flush=True)
    data = {}
    for (m, name), records in groups.items():
        k = name if name != "fixed_test" else "fixed_" + m
        data[k] = unpack(source, args.out, m, name, records)
    return data


def evaluate(source, work, args):
    data = panels(source, work, args)
    for name, children in [("CUM", ("R1", "R2", "R3")), ("FIXED", ["fixed_" + m for m in FOUR])]:
        d = join([data[c][0] for c in children])
        out = {k: join([data[c][1][k] for c in children]) for k in data[children[0]][1]}
        data[name] = d, out
    old = DOCS / "quality-inputs-20261219/results/performance.csv"
    with old.open() as stream:
        prev = {(r["round"], r["model"]): r for r in csv.DictReader(stream)}
    totals, budgets, subgroups, exchange = [], [], [], []
    for name, (d, outputs) in data.items():
        mask = np.ones(len(d["y"]), bool)
        for k, o in outputs.items():
            key = dict(panel=name, model=k)
            row = dict(**key, **metrics(d, o, mask, 20))
            if k in PRIOR and (name, k) in prev:
                base = prev[name, k]
                check(int(base["found"]) == row["found"], key)
                np.testing.assert_allclose(float(base["MAE"]), row["mae"], atol=1e-10, rtol=0)
            totals.append(row)
            for p in BUDGETS:
                picked = o["pos"] < o["size"] * p // 100
                hits = (picked & d["critical"]).sum()
                budgets.append(
                    dict(
                        **key,
                        pct=p,
                        reviewed=picked.sum(),
                        found=hits,
                        precision=hits / picked.sum(),
                        recall=ratio(hits, d["critical"].sum()),
                    )
                )
            if k in (
                "single",
                "with_NF",
                "append",
                "cv_single",
                "stage1",
                "stage2",
                "stage3",
                "iou_only",
                "threshold",
                "multi",
                "with_NF_policy",
            ):
                for field in ("period", "weather", "group", "case"):
                    for item in np.unique(d[field]):
                        block = d[field] == item
                        subgroups.append(dict(**key, by=field, value=item, **metrics(d, o, block, 20)))
        for test, ref in [
            ("stage1", "with_NF"),
            ("stage2", "stage1"),
            ("stage3", "stage2"),
            ("stage3", "single"),
            ("stage3", "with_NF"),
            ("stage3", "iou_only"),
            ("threshold", "stage2"),
            ("threshold", "iou_only"),
            ("threshold", "with_NF"),
            ("with_NF_policy", "with_NF"),
        ]:
            a, b = [outputs[k]["pos"] < outputs[k]["size"] // 5 for k in (test, ref)]
            c = d["critical"]
            exchange.append(
                dict(
                    panel=name,
                    model=test,
                    reference=ref,
                    overlap=(a & b).sum(),
                    gained=(a & ~b & c).sum(),
                    lost=(~a & b & c).sum(),
                    difference=(a & c).sum() - (b & c).sum(),
                )
            )
        print(name, len(outputs), "validated", flush=True)
    for filename, rows in [
        ("performance", totals),
        ("budgets", budgets),
        ("subgroups", subgroups),
        ("exchange", exchange),
    ]:
        csv_out(args.report / (filename + ".csv"), rows)


if __name__ == "__main__":
    evaluate(*cli(__doc__))
