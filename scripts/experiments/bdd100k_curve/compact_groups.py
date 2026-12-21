"""Sensitivity to exact duplicates and shared ID prefixes in the fixed review ledgers."""

import time
from itertools import combinations

import numpy as np
from bddio import D, R, check, read, readrows, rows, seal, verify, write
from review_compact import DEST
from review_inputs import load
from review_plan import FRESH, Q, SEEDS
from review_spatial import L, subset
from role_eval import average
from source_protocol import SRC

A = R / "24_report"
FILES = {name: D / f"{name}.csv" for name in ("train", "gp", "dev", "qa", "val")}
FILES["fresh"] = Q / (FRESH + ".csv")
SPEC = dict(
    status="Post hoc data audit. No new detector, GP, hyperparameters or selection rules.",
    purpose="Measure sensitivity to evaluations sharing image ID prefixes with accessible BDD-B0 training or calibration data. No claim that prefixes are vehicle IDs.",
    exclusion="Across both detectors, remove evaluation rows whose ID prefix occurs in any of the available train, dev, qa, or entire gp pools, and keep the smallest ID per remaining exact JPEG hash. Public detector training IDs unknown.",
    control="Also count one representative per remaining prefix, smallest ID only. Use all rows as the primary, unchanged comparison.",
    rank="Freeze all original 7 and 11/18 output ranks. Restrict to each retained set without refitting or new scoring. Select floor(N/5). Same ranks and three draws as earlier.",
    cases=["public_full", "b0_full", "b0_fresh"],
)


def prefix(x):
    return x["id"].split("-")[0]


def inventory():
    tables = {name: readrows(f) for name, f in FILES.items()}
    reports = []
    for a, b in combinations(tables, 2):
        shared_ids = {t["id"] for t in tables[a]} & {t["id"] for t in tables[b]}
        shared_sha = {t["sha256"] for t in tables[a]} & {t["sha256"] for t in tables[b]}
        pa, pb = [{prefix(t) for t in tables[key]} for key in (a, b)]
        check(not shared_ids and not shared_sha, f"duplicate across {a} / {b}")
        reports.append(
            dict(
                left=a,
                right=b,
                left_n=len(tables[a]),
                right_n=len(tables[b]),
                shared_ids=len(shared_ids),
                shared_jpeg=len(shared_sha),
                shared_prefixes=len(pa & pb),
                affected_left=sum(prefix(t) in pb for t in tables[a]),
                affected_right=sum(prefix(t) in pa for t in tables[b]),
            )
        )
    unavailable = {prefix(t) for k in ("train", "dev", "qa", "gp") for t in tables[k]}
    return tables, reports, unavailable


def retained(table, unavailable):
    already, represented = set(), set()
    clean = np.zeros(len(table), bool)
    first = clean.copy()
    for i in sorted(range(len(table)), key=lambda ix: table[ix]["id"]):
        x = table[i]
        group = prefix(x)
        if group in unavailable or x["sha256"] in already:
            continue
        clean[i] = True
        first[i] = group not in represented
        already.add(x["sha256"])
        represented.add(group)
    return {
        "original": np.ones(len(table), bool),
        "distinct": clean,
        "one_per_prefix": first,
    }


def ledger(case, seed, ids):
    v = load(DEST / f"{case}_{seed}.npz")
    np.testing.assert_array_equal(ids, v["ids"])
    order = {
        k: v[k]
        for k in ("confidence", "iou_gp7", "logit7_low", "gp7_low", "gp7_low_mass90")
    }
    if case.endswith("_full"):
        other = load(SRC / "rankings" / f"{seed}.npz")
        np.testing.assert_array_equal(v["fit"], other["fit"])
        for key in ("gp11", "gp18_event", "logit18"):
            order[key] = other[case.split("_")[0] + "_" + key]
    else:
        other = load(L / "b0_fresh_rank.npz")
        for key in ("gp11", "gp18_event", "logit18"):
            order[key] = other[f"{key}_{seed}"]
    np.testing.assert_array_equal(ids, other["ids"])
    for rank in order.values():
        np.testing.assert_array_equal(np.sort(rank), np.arange(1, len(ids) + 1))
    return order


def memberships(tables, unavailable):
    data = []
    for key in ("val", "fresh"):
        table = tables[key]
        masks = retained(table, unavailable)
        data.extend(
            dict(split=key, id=t["id"], **{k: int(v[i]) for k, v in masks.items()})
            for i, t in enumerate(table)
        )
    return data


def main():
    deps = [A / "ledger.done", SRC / "eval.done", L / "summary.done"]
    for f in deps:
        verify(f)
    if (A / "groups.done").exists():
        verify(A / "groups.done")
        return
    design = A / "group_design.json"
    if not design.exists():
        write(design, SPEC)
    check(read(design) == SPEC, "changed scope")
    tables, overlaps, unavailable = inventory()
    memberfile = A / "group_members.csv"
    data = memberships(tables, unavailable)
    if not memberfile.exists():
        rows(memberfile, data)
    check(
        readrows(memberfile) == [{k: str(v) for k, v in x.items()} for x in data],
        "different membership",
    )
    result = []
    val = load(L / "val.npz")
    for case in SPEC["cases"]:
        key = "fresh" if case.endswith("fresh") else "val"
        ids = np.asarray([t["id"] for t in tables[key]])
        masks = retained(tables[key], unavailable)
        if key == "val":
            np.testing.assert_array_equal(ids, val["ids"])
            det = case.split("_")[0]
            truth = {k: val[det + "_" + k] for k in ("iou", "gt", "pred")}
        else:
            b, truth = subset(case, False)
            np.testing.assert_array_equal(ids, b)
        low = truth["iou"] < 0.25
        miss = (truth["gt"] > 0) & (truth["pred"] == 0)
        for s in SEEDS:
            ranks = ledger(case, s, ids)
            for name, mask in masks.items():
                n = int(mask.sum())
                budget = n // 5
                for method, rank in ranks.items():
                    ix = np.flatnonzero(mask)
                    pick = ix[np.argsort(rank[ix])[:budget]]
                    result.append(
                        dict(
                            case=case,
                            scope=name,
                            method=method,
                            seed=s,
                            n=n,
                            selected=budget,
                            low=low[mask].sum(),
                            random_precision=low[mask].mean(),
                            hits=low[pick].sum(),
                            precision=low[pick].mean(),
                            recall=low[pick].sum() / low[mask].sum(),
                            miss=miss[mask].sum(),
                            miss_recall=miss[pick].sum() / miss[mask].sum(),
                        )
                    )
    stats = list(average(result, ("case", "scope", "method")))
    primary = {(r["case"], r["method"]): r for r in readrows(DEST / "primary.csv")}
    checks = 0
    for r in stats:
        k = r["case"], r["method"]
        if r["scope"] == "original" and k in primary:
            for name in ("hits", "precision", "recall", "miss_recall"):
                np.testing.assert_allclose(
                    r[name], float(primary[k][name]), rtol=0, atol=1e-12
                )
            checks += 1
    check(checks == 15, "missing original arms")
    paths = []
    for fname, content in [
        ("split_overlap", overlaps),
        ("group_sensitivity", stats),
        ("group_seeds", result),
    ]:
        f = A / (fname + ".csv")
        rows(f, content)
        paths.append(f)
    seal(
        A / "groups.done",
        [*deps, design, memberfile, *paths, *FILES.values()],
        unix=time.time(),
        originals=checks,
    )


if __name__ == "__main__":
    main()
