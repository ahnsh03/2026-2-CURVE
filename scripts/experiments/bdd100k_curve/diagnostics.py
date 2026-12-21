"""Additional checks with fixed predictions. No model selection on evaluation labels."""

import json

import numpy as np
from bddio import A, B, C, D, M, check, read, readrows, roi, rows, verify
from evaluate import get_scores, groups
from metrics import ratios


def run():
    t = read(A / "bdd_summary.json")
    x = readrows(A / "bdd_ledger.csv")
    meta = readrows(D / "val_meta.csv")
    assigned = readrows(D / "val.csv")
    group = groups(meta)
    group.update({"all": np.ones(len(x), bool)})
    verify(C / "bdd_evaluated.done")
    with np.load(A / "bdd_truth.npz") as z:
        y = {k: z[k] for k in z.files}
    z, orders = get_scores("bdd")
    n = len(x)
    check(
        [a["id"] for a in assigned] == z["ids"].tolist() == [r["id"] for r in x],
        "row identity",
    )
    k = n // 5
    gp = "gp1400_s42"
    chosen = np.argsort(orders[gp]) < k
    tag = np.array([row["sha256"] for row in assigned])
    _, idx = np.unique(tag, return_index=True)
    cohort = np.zeros(n, bool)
    cohort[idx] = True
    group["unique_rgb"] = cohort
    group["gt_positive"] = y["gt"] > 0
    group["gt_empty"] = ~group["gt_positive"]
    components = dict(
        near_miss=y["near_fn"],
        near_extra=y["near_fp"],
        off_extra=y["off_fp"],
        near_either=y["near"],
        offroad_only=(~y["near"]) & y["off_fp"],
        important=y["event"],
        strict_low=y["low"],
        low_without_event=y["low"] & ~y["event"],
        event_without_low=y["event"] & ~y["low"],
    )
    rows(
        B / "error_types.csv",
        (
            dict(
                event=label,
                n=n,
                events=a.sum(),
                prevalence=a.mean(),
                selected=k,
                hits=a[chosen].sum(),
                precision=a[chosen].mean(),
                recall=float(ratios(a[chosen].sum(), a.sum())),
            )
            for label, a in components.items()
        ),
    )
    file = B / "region_support.csv"
    native = roi()
    supports = []
    with np.load(D / "val_labels.npz") as facts:
        val = facts["lane"]
    counts = np.zeros((n, 4), np.int32)
    for j in range(0, n, 100):
        m = np.unpackbits(val[j : j + 100], axis=1)
        for i, reg in enumerate(
            [
                native < 4,
                (native == 4) | (native == 5),
                (native == 6) | (native == 7),
                native == 8,
            ]
        ):
            counts[j : j + len(m), i] = m[:, reg.flatten()].sum(1)
    check(np.array_equal(counts.sum(1), y["gt"]), "region totals")
    for name, b in group.items():
        if not b.any():
            continue
        for j, region in enumerate(["upper", "far", "near", "hood"]):
            a = counts[b, j]
            supports.append(
                dict(
                    slice=name,
                    region=region,
                    n=len(a),
                    nonempty=(a > 0).sum(),
                    gt100=(a >= 100).sum(),
                    gt200=(a >= 200).sum(),
                    pixels=a.sum(),
                )
            )
    rows(file, supports)
    sensitivity = []
    for name, b in group.items():
        if b.sum() < 5:
            continue
        for method in ["Random", "Entropy", gp, "Spatial"]:
            o = orders[method]
            sub = o[b[o]][: b.sum() // 5]
            valid_low = y["low"][b].sum()
            sensitivity.append(
                dict(
                    group=name,
                    method=method,
                    n=b.sum(),
                    local_budget=len(sub),
                    important=y["event"][b].sum(),
                    expected=y["event"][b].mean() * len(sub),
                    hits=y["event"][sub].sum(),
                    low=valid_low,
                    low_hits=y["low"][sub].sum(),
                    mean_iou=np.nanmean(y["iou"][b])
                    if np.isfinite(y["iou"][b]).any()
                    else np.nan,
                    selected_iou=np.nanmean(y["iou"][sub])
                    if np.isfinite(y["iou"][sub]).any()
                    else np.nan,
                )
            )
    rows(B / "within_group_sensitivity.csv", sensitivity)
    comp = []
    for model in ["bdd", "transfer"]:
        if not (C / (model + "_evaluated.done")).exists():
            continue
        verify(C / (model + "_evaluated.done"))
        info = read(A / (model + "_summary.json"))
        r = readrows(A / (model + "_methods.csv"))
        rd = readrows(A / (model + "_random.csv"))
        for budget in [5, 10, 20]:
            f = budget / 100
            g = [
                q
                for q in r
                if int(q["budget"]) == budget
                and q["method"] in ("Random", "Entropy", gp, "Spatial", "GP22", "Gate")
            ]
            u = [q for q in rd if int(q["budget"]) == budget]

            def mean(a, key):
                return float(np.mean([float(v[key]) for v in a]))

            expected = dict(
                model=model,
                budget=budget,
                method="Random-expectation",
                candidates=n,
                reviewed=int(n * f),
                errors=info["important"],
                hits=info["important"] * f,
                precision=info["important"] / n,
                recall=f,
                lift=1.0,
                low=info["low"],
                low_hits=info["low"] * f,
                low_recall=f,
                mean_selected_iou=info["mean_iou"],
            )
            comp.append(expected)
            for m, a in [("Random-1000-mean", u)] + [(q["method"], [q]) for q in g]:
                comp.append(
                    dict(
                        expected,
                        method=m,
                        **{
                            col: mean(a, col)
                            for col in [
                                "hits",
                                "precision",
                                "recall",
                                "lift",
                                "low_hits",
                                "low_recall",
                            ]
                        },
                        mean_selected_iou=mean(a, "selected_mean_iou"),
                    )
                )
    rows(B / "selection_comparison.csv", comp)
    fields = [
        "n",
        "valid",
        "mean_iou",
        "pooled_iou",
        "tol_f1",
        "empty_gt_only",
        "empty_pred_only",
        "empty_both",
        "important",
        "low",
    ]
    baseline = []
    for name, info in [("BDD-B0_dev", read(M / "dev.json")["lane"]), ("BDD-B0_val", t)]:
        baseline.append(dict(model=name, **{field: info[field] for field in fields}))
    if (A / "transfer_summary.json").exists():
        baseline.append(
            dict(
                model="MORAI-GP-R3_val",
                **{field: read(A / "transfer_summary.json")[field] for field in fields},
            )
        )
    rows(B / "baseline_metrics.csv", baseline)
    rows(B / "quality_estimation.csv", readrows(A / "bdd_learning_curve.csv"))
    rows(B / "environment_breakdown.csv", readrows(A / "bdd_environment.csv"))
    log = [json.loads(v) for v in (M / "steps.jsonl").read_text().splitlines()]
    rows(
        B / "training_progress.csv",
        (
            dict(
                step=e["step"],
                seconds=e["seconds"],
                loss=e["loss"],
                lr=e["lr"],
                dev128_drive_iou=e.get("probe_iou", ["", ""])[0],
                dev128_lane_iou=e.get("probe_iou", ["", ""])[1],
            )
            for e in log
        ),
    )
    print(
        "Counts",
        n,
        "Unique",
        len(idx),
        "masks with GT in fixed hood ROI",
        int((counts[:, 3] > 0).sum()),
    )
    print(
        "Group-support, review confusion, within-group data and per-budget results exported."
    )


if __name__ == "__main__":
    run()
