"""Open BDD validation labels only after the independent selection artifacts are sealed."""

import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from bddio import (
    BUDGETS,
    SEED,
    SEEDS,
    SIZES,
    A,
    C,
    D,
    G,
    S,
    binary,
    check,
    read,
    readrows,
    rows,
    save,
    seal,
    sha,
    verify,
    write,
)
from metrics import counts, load, ratios, score
from scipy.stats import spearmanr


def validation(ids):
    check(verify(C / "bdd_sealed.done")["n"] == len(ids), "candidate count")
    if (C / "labels.done").exists():
        verify(C / "labels.done")
        return
    from prepare import ARCH, FILES, index

    z = zipfile.ZipFile(ARCH / (FILES[1] + ".zip"))
    entries = index(z, ".png")["val"]
    masks = np.empty((len(ids), 28800), np.uint8)
    sizes = np.empty((len(ids), 2), np.int64)

    def convert(i):
        raw = z.read(entries[ids[i]])
        m, n, _ = binary(raw)
        masks[i] = np.packbits(m)
        sizes[i] = [n, m.sum()]

    with ThreadPoolExecutor(4) as pool:
        for a in range(0, len(ids), 256):
            list(pool.map(convert, range(a, min(a + 256, len(ids)))))
    save(D / "val_labels.npz", ids=ids, lane=masks, support=sizes)
    arc = ARCH / "det20.zip"
    check(
        sha(arc) == "6d979f81923ca41dfe56b00e46cfb81d8b7ec302fed1a31c764bbfe3bd8a3c13",
        "metadata identity",
    )
    with zipfile.ZipFile(arc) as z:
        info = json.load(z.open("bdd100k/labels/det_20/det_val.json"))
    by_id = {Path(q["name"]).stem: q["attributes"] for q in info}
    check(len(by_id) == len(info), "duplicate tag ID")

    def norm(tag):
        return tag if tag and tag not in ("undefined", "unknown", "NA") else "unknown"

    rows(
        D / "val_meta.csv",
        (
            dict(
                id=i,
                **{
                    k: norm(by_id.get(i, {}).get(k))
                    for k in ["weather", "timeofday", "scene"]
                },
            )
            for i in ids
        ),
    )
    seal(
        C / "labels.done",
        [D / "val_labels.npz", D / "val_meta.csv"],
        no_tag=len(set(ids) - by_id.keys()),
        det20_sha=sha(arc),
        empty=int((sizes[:, 0] == 0).sum()),
        lost=int(((sizes[:, 0] > 0) & (sizes[:, 1] == 0)).sum()),
    )


def stat(y, x):
    mask = np.isfinite(y) & np.isfinite(x)
    a, b = y[mask], x[mask]
    rho = (
        spearmanr(a, b).statistic
        if len(a) and np.ptp(a) > 0 and np.ptp(b) > 0
        else np.nan
    )
    return dict(
        valid=len(a),
        mae=float(np.mean(np.abs(a - b))),
        rmse=float(np.sqrt(np.mean((a - b) ** 2))),
        spearman=float(rho),
    )


def hit(n, k, e, h):
    return dict(
        n=n,
        k=k,
        errors=e,
        hits=h,
        precision=h / k,
        recall=float(ratios(h, e)),
        lift=float(ratios(h * n, k * e)),
        max_lift=float(ratios(min(k, e) * n, k * e)),
        diff_pp=100 * (h / k - e / n),
    )


def compute(y, ix):
    x = y["iou"][ix]
    return dict(
        **hit(
            len(y["event"]), len(ix), int(y["event"].sum()), int(y["event"][ix].sum())
        ),
        low_hits=int(y["low"][ix].sum()),
        low_recall=float(ratios(y["low"][ix].sum(), y["low"].sum())),
        selected_valid=int(np.isfinite(x).sum()),
        selected_mean_iou=float(np.nanmean(x)),
    )


def bootstrap(y, orders):
    # Multinomial counts by full BDD clip ID. With one image per clip a
    # cumulative count along a fixed total order re-ranks replicated samples.
    g = np.random.default_rng(SEED)
    n = len(y)
    k = n // 5
    keys = list(orders)
    values = {name: [] for name in [*keys, "ExpectedRD"]}
    for _ in range(2000):
        c = np.bincount(g.integers(n, size=n), minlength=n)
        values["ExpectedRD"].append(np.dot(y, c) / n)
        for key, idx in orders.items():
            w = c[idx]
            t = w.cumsum()
            end = t.searchsorted(k)
            h = np.dot(y[idx[: end + 1]], w[: end + 1]) - (t[end] - k) * int(
                y[idx[end]]
            )
            values[key].append(h / k)
    for name in keys:
        for ref in ["ExpectedRD", "Entropy"]:
            if name == ref:
                continue
            v = 100 * (np.array(values[name]) - values[ref])
            yield dict(
                method=name,
                reference=ref,
                lower_pp=np.quantile(v, 0.025),
                upper_pp=np.quantile(v, 0.975),
                draws=len(v),
            )


def get_scores(group):
    verify(C / (group + "_sealed.done"))
    with np.load(S / (group + "_scores.npz")) as file:
        z = {k: file[k] for k in file.files}
    return z, {k[6:]: v for k, v in z.items() if k.startswith("order_")}


def groups(meta):
    out = {}
    for column in ("timeofday", "weather", "scene"):
        tags = np.array([r[column] for r in meta])
        for a in np.unique(tags):
            out[f"{column}/{a}"] = tags == a
    out["subset/rainy_night"] = out.get("weather/rainy", False) & out["timeofday/night"]
    return out


def run(group):
    z, orders = get_scores(group)
    ids = z["ids"]
    n = len(ids)
    check(len(set(ids)) == n, "ID mismatch")
    validation(ids)
    pred = load("val" if group == "bdd" else "transfer", ("masks",))
    with np.load(D / "val_labels.npz") as labels:
        check(
            np.array_equal(labels["ids"], ids) and np.array_equal(pred["ids"], ids),
            "evaluation pairing",
        )
        y = score(pred["masks"], labels["lane"])
    del pred
    save(A / (group + "_truth.npz"), ids=ids, **y)
    core = "gp1400_s42" if group == "bdd" else "GP22"
    key = core if group == "bdd" else "gp"
    mu = z[key]
    sd = z["sd_" + key] if group == "bdd" else z["sd"]
    meta = readrows(D / "val_meta.csv")
    check([m["id"] for m in meta] == ids.tolist(), "metadata alignment")
    names = ["Random", "Entropy", core, "Spatial" if group == "bdd" else "Gate"]
    ranks = {k: np.argsort(orders[k]) + 1 for k in names}
    rows(
        A / (group + "_ledger.csv"),
        (
            dict(
                **row,
                estimate=mu[i],
                sd=sd[i],
                **{k: v[i] for k, v in y.items()},
                **{"rank_" + k: v[i] for k, v in ranks.items()},
            )
            for i, row in enumerate(meta)
        ),
    )
    result = counts(y)
    result.update(stat(y["iou"], mu))
    ok = np.isfinite(y["iou"])
    err = np.abs(y["iou"] - mu)
    result["uncertainty_rho"] = stat(err, sd)["spearman"]
    if group == "transfer":
        result["ood"] = int(z["ood"].sum())
    write(A / (group + "_summary.json"), result)
    print(group, result, flush=True)
    evalrows = []
    for budget in BUDGETS:
        k = n * budget // 100
        for name, o in orders.items():
            evalrows.append(dict(method=name, budget=budget, **compute(y, o[:k])))
    rows(A / (group + "_methods.csv"), evalrows)
    allkeys = {k: orders[k] for k in names[1:]}
    rows(A / (group + "_ci.csv"), bootstrap(y["event"].astype(np.int64), allkeys))
    # An explicit 1,000-draw random baseline in addition to the exact expectation.
    rg = np.random.default_rng(SEED)
    draws = []
    for j in range(1000):
        ix = rg.permutation(n)
        for budget in BUDGETS:
            a = ix[: n * budget // 100]
            draws.append(dict(draw=j, budget=budget, **compute(y, a)))
    rows(A / (group + "_random.csv"), draws)
    slices = groups(meta)
    if group == "transfer":
        slices.update({"ood/yes": z["ood"], "ood/no": ~z["ood"]})
    sub = []
    for tag, b in slices.items():
        if not b.any():
            continue
        for k in names:
            chosen = b & (ranks[k] <= n // 5)
            sub.append(
                dict(
                    group=tag,
                    method=k,
                    n=b.sum(),
                    important=y["event"][b].sum(),
                    prevalence=y["event"][b].mean(),
                    selected=chosen.sum(),
                    hits=y["event"][chosen].sum(),
                    precision=float(ratios(y["event"][chosen].sum(), chosen.sum())),
                    recall=float(ratios(y["event"][chosen].sum(), y["event"][b].sum())),
                    true_iou=np.nanmean(y["iou"][b]),
                    **stat(y["iou"][b], mu[b]),
                )
            )
    rows(A / (group + "_environment.csv"), sub)
    uncertainty = []
    for j, ix in enumerate(np.array_split(np.where(ok)[0][np.argsort(sd[ok])], 5)):
        uncertainty.append(
            dict(
                quintile=j + 1,
                n=len(ix),
                mean_sd=sd[ix].mean(),
                mae=err[ix].mean(),
                IoU=y["iou"][ix].mean(),
                important=y["event"][ix].mean(),
            )
        )
    rows(A / (group + "_uncertainty.csv"), uncertainty)
    if group == "bdd":
        repeated = []
        for m in SIZES:
            for seed in SEEDS:
                name = f"gp{m}_s{seed}"
                info = read(G / (name + ".json"))
                q = next(
                    v for v in evalrows if v["method"] == name and v["budget"] == 20
                )
                repeated.append(
                    dict(
                        labels=m,
                        seed=seed,
                        n_used=info["n_used"],
                        **stat(y["iou"], z[name]),
                        **q,
                    )
                )
        rows(A / "bdd_learning_curve.csv", repeated)
        agg = []
        for m in SIZES:
            rec = dict(labels=m)
            for field in (
                "n_used",
                "mae",
                "rmse",
                "spearman",
                "hits",
                "precision",
                "recall",
                "lift",
                "low_hits",
                "low_recall",
                "selected_mean_iou",
            ):
                a = np.array([v[field] for v in repeated if v["labels"] == m])
                rec[field] = a.mean()
                rec[field + "_std"] = a.std(ddof=1)
            agg.append(rec)
        rows(A / "bdd_aggregate.csv", agg)
    seal(
        C / (group + "_evaluated.done"),
        sorted(A.glob(group + "_*"))
        + [C / (group + "_sealed.done"), C / "labels.done"],
    )


if __name__ == "__main__":
    import sys

    run("transfer" if "--transfer" in sys.argv else "bdd")
