"""Fixed-budget adjudication, group diagnostics and calibration-size comparisons."""

import time
from pathlib import Path

import numpy as np
from bddio import check, rows, seal, sha, verify
from medium_rank import overlap
from review_inputs import load
from review_labels import ARM, RULES
from review_plan import CASES, DIRECT, FITTED, SEEDS, SIZES, THRESHOLD, Q
from review_rank import key
from role_eval import average, num, quality
from role_rank import order
from role_truth import KEYS


def masks(y, score):
    t = y["t"]
    attrs = {k: y[k] for k in KEYS}
    gt = (t[:, 0] + t[:, 2]) > 0
    pred = (t[:, 0] + t[:, 1]) > 0
    high = order(-score["confidence"], y["ids"]) <= len(gt) // 4
    yield "all", "all", np.ones(len(gt), bool)
    for k, a in attrs.items():
        for v in sorted(np.unique(a)):
            yield k, v, a == v
    yield (
        "combined",
        "rain_night",
        (attrs["timeofday"] == "night") & (attrs["weather"] == "rainy"),
    )
    yield "mask", "blank_both", ~gt & ~pred
    yield "mask", "miss_all", gt & ~pred
    yield "mask", "false_only", ~gt & pred
    yield "mask", "both_present", gt & pred
    yield "confidence", "high", high
    yield "confidence", "other", ~high


def assess(y, low, chosen, mask):
    n = mask.sum()
    nlow = (low & mask).sum()
    k = chosen[mask].sum()
    h = chosen[mask & low].sum()
    valid = mask & np.isfinite(y)
    return dict(
        total=n,
        defined=valid.sum(),
        low=nlow,
        base_rate=num(nlow, n),
        selected=k,
        hits=h,
        precision=num(h, k),
        recall=num(h, nlow),
        lift=num(num(h, k), num(nlow, n)),
        global_share=num(k, chosen.sum()),
        valid_selected=chosen[valid].sum(),
        mean_selected_iou=num((y[valid] * chosen[valid]).sum(), chosen[valid].sum()),
    )


def qr(y, score):
    if score is not None and np.isfinite(y).sum() >= 2:
        return quality(y, score)
    return {k: np.nan for k in ("mae", "bias", "rmse", "within_010", "p90", "spearman")}


def methods():
    yield "random", 0
    for m in DIRECT:
        yield m, 0
    for m in FITTED:
        for s in SEEDS:
            yield m, s


def summarize(case):
    truth = load(Q / f"{case}_truth.npz")
    z = load(Q / f"{case}_scores.npz")
    np.testing.assert_array_equal(truth["ids"], z["ids"])
    y = overlap(truth["t"])
    low = y < THRESHOLD
    budget = len(y) // 5
    groups = list(masks(truth, z))
    tables = []
    for m, s in methods():
        name = key(m, s)
        selected = (
            np.full(len(y), 0.2)
            if m == "random"
            else (z["rank_" + name] <= budget).astype(float)
        )
        check(np.isclose(selected.sum(), budget), "unequal budget")
        score = z[name] if m in ("gp11", "gp24", "isotonic") else None
        for group, val, mask in groups:
            q = qr(y[mask], score[mask] if score is not None else None)
            tables.append(
                dict(
                    case=case,
                    method=m,
                    seed=s,
                    group=group,
                    value=val,
                    **assess(y, low, selected, mask),
                    **q,
                )
            )
    curve = []
    full = np.ones(len(y), bool)
    for s in SEEDS:
        a = load(Q / f"{case}_curve_{s}.npz")
        np.testing.assert_array_equal(a["ids"], z["ids"])
        for rule in RULES:
            for n in SIZES:
                for m in ARM:
                    name = f"{rule}_{n}_{m}"
                    cost = a[name]
                    if rule == "random" and n == 1400:
                        np.testing.assert_allclose(
                            cost, z[key(m, s)], rtol=0, atol=1e-11
                        )
                    pick = a["rank_" + name] <= budget
                    curve.append(
                        dict(
                            case=case,
                            method=m,
                            seed=s,
                            acquisition=rule,
                            labels=n,
                            **assess(y, low, pick, full),
                            **qr(y, cost if m != "gp18_event" else None),
                        )
                    )
    uncertainties = []
    for s in SEEDS:
        sd = z[key("latent_sd", s)]
        err = np.abs(z[key("gp11", s)] - y)
        ok = np.flatnonzero(np.isfinite(y))
        bins = np.array_split(ok[np.argsort(sd[ok])], 5)
        for i, idx in enumerate(bins):
            uncertainties.append(
                dict(
                    case=case,
                    seed=s,
                    quintile=i + 1,
                    n=len(idx),
                    mean_latent_sd=sd[idx].mean(),
                    mae=err[idx].mean(),
                    low_rate=low[idx].mean(),
                    fraction_error_gt_01=(err[idx] > 0.1).mean(),
                )
            )
    return tables, curve, uncertainties


def main():
    verify(Q / "truth.done")
    if (Q / "eval.done").exists():
        verify(Q / "eval.done")
        return
    allrows, curve, uncertainty = [], [], []
    for case in CASES:
        a, b, c = summarize(case)
        allrows.extend(a)
        curve.extend(b)
        uncertainty.extend(c)
    full = [r for r in allrows if r["group"] == "all"]
    strata = [r for r in allrows if r["group"] != "all"]
    paths = []
    for name, table, keys in (
        ("comparison", full, ("case", "method")),
        ("strata", strata, ("case", "method", "group", "value")),
        ("label_curve", curve, ("case", "method", "acquisition", "labels")),
        ("uncertainty", uncertainty, ("case", "quintile")),
    ):
        dst = Q / (name + ".csv")
        raw = Q / (name + "_seeds.csv")
        rows(raw, table)
        if name == "comparison":
            table = [
                {k: v for k, v in r.items() if k not in ("group", "value")}
                for r in table
            ]
        rows(dst, average(table, keys))
        paths.extend([dst, raw])
    seal(
        Q / "eval.done",
        paths + [Q / "truth.done"],
        unix=time.time(),
        code=sha(Path(__file__)),
    )
    print(len(full), "main,", len(curve), "label budget rows", flush=True)


if __name__ == "__main__":
    main()
