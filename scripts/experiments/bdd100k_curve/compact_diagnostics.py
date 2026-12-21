"""Matched 8000-image prefix and environment summaries from already frozen rankings."""

import time
import numpy as np
from bddio import D, R, check, readrows, rows, seal, verify
from review_compact import DEST
from review_inputs import load
from review_plan import SEEDS
from review_spatial import L
from role_eval import average
from source_rank import DETS

A = R / "24_report"
METHODS = (
    "confidence",
    "confidence_mass90",
    "iou_gp7",
    "gp7_low",
    "gp7_low_mass90",
    "logit7_low",
    "logit7_low_mass90",
    "gp7_spatial",
)


def division(a, b):
    return a / b if b else np.nan


def summary(mask, chosen, y, mu, event, miss):
    low = y < 0.25
    hit = (mask & low & chosen).sum()
    n = mask.sum()
    selected = (mask & chosen).sum()
    valid = mask & np.isfinite(y)
    err = abs(y[valid] - mu[valid])
    return dict(
        n=n,
        defined=valid.sum(),
        mae=err.mean() if len(err) else np.nan,
        within_010=np.mean(err <= 0.10) if len(err) else np.nan,
        bias=(mu[valid] - y[valid]).mean() if len(err) else np.nan,
        low=(mask & low).sum(),
        low_rate=low[mask].mean(),
        selected=selected,
        selected_fraction=selected / n,
        hits=hit,
        precision=division(hit, selected),
        recall=division(hit, (low & mask).sum()),
        full_misses=(mask & miss).sum(),
        miss_caught=(mask & miss & chosen).sum(),
        miss_recall=division((mask & chosen & miss).sum(), (mask & miss).sum()),
        spatial=(event & mask).sum(),
        spatial_precision=division((mask & event & chosen).sum(), selected),
    )


def main():
    dependencies = [DEST / "summary.done", A / "compact.done", L / "summary.done"]
    for marker in dependencies:
        verify(marker)
    if (A / "matched.done").exists():
        verify(A / "matched.done")
        return
    meta = readrows(D / "val_meta.csv")
    t = load(L / "val.npz")
    np.testing.assert_array_equal([r["id"] for r in meta], t["ids"])
    location = {item: i for i, item in enumerate(t["ids"])}
    all_results = []
    for m in DETS:
        for seed in SEEDS:
            full = load(DEST / f"{m}_full_{seed}.npz")
            target = load(DEST / f"{m}_val_{seed}.npz")
            np.testing.assert_array_equal(full["ids"], t["ids"])
            test = np.array([location[i] for i in target["ids"]])
            check(len(test) == 8000 and len(set(test)) == 8000, "matched image set")
            for label, z, ix in (
                ("train_full", full, np.arange(10000)),
                ("train_8k", full, test),
                ("cal_8k", target, test),
            ):
                source = ix if label != "cal_8k" else np.arange(len(ix))
                np.testing.assert_array_equal(z["ids"][source], t["ids"][ix])
                check(set(z["fit"]).isdisjoint(t["ids"][ix]), "overlap")
                mu = z["estimated"][source]
                y = t[m + "_iou"][ix]
                event = t[m + "_event"][ix]
                missed = (t[m + "_pred"][ix] == 0) & (t[m + "_gt"][ix] > 0)
                groups = {"all": {"all": np.ones(len(ix), bool)}}
                for k in ("weather", "timeofday", "scene"):
                    tags = np.array([meta[i][k] for i in ix])
                    groups[k] = {tag: tags == tag for tag in np.unique(tags)}
                for method in METHODS:
                    k = len(ix) // 5
                    chosen = np.zeros(len(ix), bool)
                    chosen[np.argsort(z[method][source])[:k]] = True
                    for group, items in groups.items():
                        measurements = []
                        for name, mask in items.items():
                            observed = summary(mask, chosen, y, mu, event, missed)
                            measurements.append(observed)
                            all_results.append(
                                dict(
                                    detector=m,
                                    fit=label,
                                    method=method,
                                    group=group,
                                    tag=name,
                                    seed=seed,
                                    **observed,
                                )
                            )
                        check(
                            sum(r["selected"] for r in measurements) == k
                            and sum(r["n"] for r in measurements) == len(ix),
                            "strata accounting",
                        )
    cols = ("detector", "fit", "method", "group", "tag")
    avg = list(average(all_results, cols))
    original = {(r["case"], r["method"]): r for r in readrows(DEST / "primary.csv")}
    overall = []
    for r in avg:
        if r["group"] != "all":
            continue
        overall.append(r)
        if r["fit"] != "train_8k":
            ref = original[
                r["detector"] + ("_full" if r["fit"] == "train_full" else "_val"),
                r["method"],
            ]
            for key in (
                "precision",
                "recall",
                "hits",
                "miss_recall",
                "spatial_precision",
            ):
                np.testing.assert_allclose(r[key], float(ref[key]), atol=1e-12, rtol=0)
    paths = []
    for label, data in [
        ("matched_8k", overall),
        ("environment", avg),
        ("environment_seeds", all_results),
    ]:
        dest = A / (label + ".csv")
        rows(dest, data)
        paths.append(dest)
    seal(
        A / "matched.done",
        [*paths, *dependencies, D / "val_meta.csv"],
        unix=time.time(),
    )


if __name__ == "__main__":
    main()
