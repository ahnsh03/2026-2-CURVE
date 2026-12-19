"""Evaluation only. Verify every sealed review file for all four rounds before reading GT."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from archive import DOCS, PARENTS, check, read, sha
from blind import check_plan, verify
from dataset import archived_labels, csv_out, raw_features, split_audit, training
from scipy.stats import spearmanr
from sources import EVAL, FOUR, setup
from study import cases, factors

NBOOT = 2000


def ratio(a, b):
    return float(a / b) if b else ""


def indicators(data, z, mask, base):
    y = data["y"][mask, 0]
    mu = z["mu"][mask]
    valid = np.isfinite(y)
    delta = mu[valid] - y[valid]
    picked = z["picked"][mask]
    crit = data["critical"][mask]
    n = int(picked.sum())
    found = int(np.sum(crit & picked))
    rho = spearmanr(mu[valid], y[valid]).statistic if valid.sum() >= 2 else ""
    out = dict(
        n=len(crit),
        defined=int(valid.sum()),
        reviewed=n,
        critical=int(crit.sum()),
        found=found,
        precision=ratio(found, n),
        recall=ratio(found, crit.sum()),
        MAE=abs(delta).mean() if len(delta) else "",
        RMSE=np.sqrt(np.mean(delta**2)) if len(delta) else "",
        bias=delta.mean() if len(delta) else "",
        spearman=rho,
        overlap_28=int((picked & base[mask]).sum()),
    )
    for key in ("near_fn", "near_fp", "off_fp", "far_error", "HH", "low"):
        flags = data[key][mask]
        total = int(flags.sum())
        hit = int(np.sum(flags & picked))
        out.update({key + "_total": total, key + "_found": hit, key + "_recall": ratio(hit, total)})
    out.update(HH_n=int(data["HH_case"][mask].sum()))
    return out


def summarize(role, data, outputs, plan, tab):
    whole = slice(None)
    original = outputs["old28"]["picked"]
    for name, z in outputs.items():
        cfg = plan["recipes"][name]
        key = dict(round=role, model=name)
        meta = dict(
            features=len(cfg["columns"]), passes=len(cfg["views"]) + 1, length_policy=cfg["length"]
        )
        tab["performance"].append({**key, **meta, **indicators(data, z, whole, original)})
        for pct in plan["budgets_pct"]:
            flags = z["pct" + str(pct)]
            hit = int((flags & data["critical"]).sum())
            tab["budgets"].append(
                dict(
                    **key,
                    budget_pct=pct,
                    reviewed=flags.sum(),
                    found=hit,
                    precision=hit / flags.sum(),
                    recall=hit / data["critical"].sum(),
                )
            )
        if name not in (
            "old28",
            "base25",
            "single",
            "double",
            "multi",
            "small",
            "session_best",
            "with_H",
            "with_lightY",
            "with_D",
            "with_NF",
            "with_area",
            "plus_shift",
            "plus_flip",
            "plus_light",
            "hits",
            "append",
            "hits_extra",
            "append_extra",
        ):
            continue
        for field in ("period", "environment", "group", "case"):
            for value in np.unique(data[field]):
                mask = data[field] == value
                tab["subgroups"].append(
                    dict(**key, by=field, value=value, **indicators(data, z, mask, original))
                )
        for i in range(10):
            mask = np.minimum((z["mu"] * 10).astype(int), 9) == i
            valid = mask & np.isfinite(data["y"][:, 0])
            if valid.any():
                tab["calibration"].append(
                    dict(
                        **key,
                        bin_min=i / 10,
                        n=valid.sum(),
                        prediction=z["mu"][valid].mean(),
                        observed=data["y"][valid, 0].mean(),
                        critical=ratio(data["critical"][mask].sum(), mask.sum()),
                    )
                )
    for name, z in outputs.items():
        for ref in ("base25", "old28", "single"):
            if ref == name:
                continue
            x = z["picked"]
            y = outputs[ref]["picked"]
            c = data["critical"]
            gain = (x & ~y & c).sum()
            loss = (~x & y & c).sum()
            tab["exchange"].append(
                dict(
                    round=role,
                    model=name,
                    reference=ref,
                    overlap=(x & y).sum(),
                    gained=gain,
                    lost=loss,
                    net=gain - loss,
                )
            )


def replicate(weights, order, critical, k):
    """Paired bootstrap with the exact 20% budget on each resampled list.

    Replicated copies can straddle the boundary. Fractional last copy keeps exactly
    one fifth of total resampled weight, then express yields per k reviews.
    """
    w = weights[:, order]
    rem = weights.sum(1)[:, None] / 5 - (np.cumsum(w, axis=1, dtype=np.int32) - w)
    used = np.minimum(w, np.maximum(rem, 0))
    return (used @ critical[order].astype(float)) * (k / (weights.sum(1) / 5))


def bootstrap(data, outputs, keys, rng):
    sessions, inv = np.unique(data["session"], return_inverse=True)
    n = len(sessions)
    valid = np.isfinite(data["y"][:, 0])
    err = np.column_stack([abs(outputs[k]["mu"][valid] - data["y"][valid, 0]) for k in keys])
    acc = []
    for i in range(0, NBOOT, 20):
        draws = rng.integers(n, size=(min(20, NBOOT - i), n))
        weights = np.stack([np.bincount(x, minlength=n)[inv] for x in draws]).astype(np.int16)
        hits = np.column_stack(
            [replicate(weights, outputs[k]["order"], data["critical"], len(inv) // 5) for k in keys]
        )
        nvalid = weights[:, valid].sum(1)
        mae = weights[:, valid].astype(float) @ err / nvalid[:, None]
        acc.append(np.concatenate((hits, mae * valid.sum()), axis=1))
    return np.concatenate(acc), int(valid.sum())


def intervals(tab, scope, keys, results):
    samples = sum(x[0] for x in results)
    n = sum(x[1] for x in results)
    hits, errors = np.split(samples, 2, axis=1)
    scores = {r["model"]: r for r in tab["performance"] if r["round"] == scope}
    for i, a in enumerate(keys):
        for b in ("old28", "base25", "single"):
            if a == b:
                continue
            j = keys.index(b)
            lower, upper = np.quantile(hits[:, i] - hits[:, j], [0.025, 0.975])
            lmae, hmae = np.quantile((errors[:, i] - errors[:, j]) / n, [0.025, 0.975])
            tab["paired"].append(
                dict(
                    round=scope,
                    model=a,
                    reference=b,
                    replicates=NBOOT,
                    delta_found=scores[a]["found"] - scores[b]["found"],
                    found_p025=lower,
                    found_p975=upper,
                    delta_MAE=scores[a]["MAE"] - scores[b]["MAE"],
                    MAE_p025=lmae,
                    MAE_p975=hmae,
                )
            )


def baseline_checks(tab):
    lookup = {"old28": "G1-1", "base25": "G2-0", "old26": "G2-1", "old27NF": "G2-2"}
    source = DOCS / "disagreement-20261219/results"
    prior = {}
    for filename in ("rounds.csv", "summary.csv"):
        with (source / filename).open() as f:
            for row in csv.DictReader(f):
                if row["policy"] == "auto":
                    prior[row["round"], row["variant"]] = row
    for row in tab["performance"]:
        name, role = row["model"], row["round"]
        if name not in lookup:
            continue
        if role == "TN":
            if name == "old28":
                check(row["critical"] == 2896 and row["found"] == 1052, role)
            continue
        original = prior["all" if role == "CUM" else role[-1], lookup[name]]
        for key in (
            "found",
            "defined",
            "near_fn_found",
            "near_fp_found",
            "off_fp_found",
            "HH_small_found",
            "MAE",
            "RMSE",
            "spearman",
            "overlap_28",
        ):
            np.testing.assert_allclose(
                row[key.replace("HH_small", "HH")], float(original[key]), atol=1.0e-9, rtol=0
            )


def read_outputs(work, role, plan, n, tab):
    results = {}
    for key in plan["recipes"]:
        path = work / "reviews" / role / (key + ".npz")
        with np.load(path) as z:
            values = {k: z[k] for k in ("order", "mu")}
            for pct in plan["budgets_pct"]:
                mask = np.zeros(n, bool)
                mask[z["order"][: int(n * pct / 100)]] = True
                values["pct" + str(pct)] = mask
            values["picked"] = values["pct20"]
            results[key] = values
            tab["timings"].append(
                dict(
                    round=role,
                    model=key,
                    **{
                        k: z[k].item()
                        for k in (
                            "active",
                            "length",
                            "multiplier",
                            "eligible",
                            "prepare_s",
                            "fit_s",
                            "cal_s",
                            "inference_s",
                        )
                    },
                )
            )
    return results


def concat(rows):
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0] if k != "order"}


def assess(source, work, report):
    plan = check_plan(source, work)
    seals = {m: verify(source, work, m) for m in FOUR}
    tab = defaultdict(list)
    tab["overlap"] = split_audit(source)
    inputs = {}
    # Hash-check the underlying feature shards, not only their receipts.
    for m, role in EVAL.items():
        d, _ = raw_features(source, work, m, role, geometry=True)
        case = cases(factors(d["nf"]), seals[m]["cutoffs"])
        inputs[m] = dict(
            session=d["session"],
            period=d["period"],
            group=d["group"],
            case=case,
            environment=np.char.add(np.char.add(d["weather"], "/"), d["period"]),
            HH_case=case == "HH_small",
        )
        for r in ("GP_fit", "GP_cal", role):
            info = read(work / "features" / f"{m}-{r}" / "complete.json")
            tab["extraction"].append(
                dict(
                    parent=m,
                    split=r,
                    n=info["n"],
                    seconds=info["seconds"],
                    ms_frame=1000 * info["seconds"] / info["n"],
                    tf32=info["tf32"],
                    deterministic=info["deterministic"],
                    receipt=sha(work / "features" / f"{m}-{r}" / "complete.json"),
                )
            )
        _, _, parts = training(source, work, m, geometry=True, reserve=m != "GP3")
        for k, p in parts.items():
            tab["splits"].append(
                dict(
                    parent=m,
                    split=k,
                    n=len(p["ids"]),
                    sessions=len(set(p["session"])),
                    roads=len(set(p["road"])),
                    cal_shared_rows=np.isin(p["session"], parts["cal"]["session"]).sum(),
                    day=(p["period"] == "day").sum(),
                    transition=(p["period"] == "transition").sum(),
                    night=(p["period"] == "night").sum(),
                    critical=p["critical"].sum(),
                )
            )
        for name, rec in seals[m]["files"].items():
            tab["selections"].append(
                dict(
                    round=role,
                    parent=m,
                    model=name,
                    model_sha256=seals[m]["parent"],
                    prior_exact=rec["previous_exact"],
                    plan=seals[m]["plan"],
                    review_sha256=rec["review_sha256"],
                    old28_mu_max_abs=seals[m]["max_mu_error"],
                )
            )
    print("All lists and features verified, evaluating held-out targets", flush=True)
    runs = []
    for m, role in EVAL.items():
        d = inputs[m]
        n = len(d["session"])
        y, _, flags = archived_labels(source, m, role, n)
        d.update(y=y, **flags, HH=d["HH_case"] & flags["critical"], low=y[:, 0] < 0.5)
        out = read_outputs(work, role, plan, n, tab)
        summarize(role, d, out, plan, tab)
        runs.append(out)
    cum = concat([inputs[m] for m in PARENTS])
    outputs = {k: concat([r[k] for r in runs[:3]]) for k in runs[0]}
    summarize("CUM", cum, outputs, plan, tab)
    baseline_checks(tab)
    keys = [
        k
        for k in (
            "old28",
            "base25",
            "single",
            "double",
            "multi",
            "small",
            "session_best",
            "with_H",
            "with_lightY",
            "with_D",
            "with_NF",
            "with_area",
            "plus_shift",
            "plus_flip",
            "plus_light",
            "hits",
            "hits_extra",
            "append",
            "append_extra",
        )
        if k in outputs
    ]
    rng = np.random.default_rng(20261219)
    samples = []
    for (m, role), z in zip(EVAL.items(), runs):
        samples.append(bootstrap(inputs[m], z, keys, rng))
        intervals(tab, role, keys, samples[-1:])
        print("paired", role, flush=True)
    intervals(tab, "CUM", keys, samples[:3])
    report.mkdir(exist_ok=True, parents=True)
    for key, rows in tab.items():
        csv_out(report / (key + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    source, work, args = setup(parser)
    assess(source, work, args.report)
