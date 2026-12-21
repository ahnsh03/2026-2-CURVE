"""Cross-check the full-val extension and assemble compact tables for human review."""

from collections import defaultdict
import time
import numpy as np
from bddio import R, check, readrows, read, rows, seal, verify, write
from medium_plan import U
from review_inputs import load
from review_modalities import OUT, GROUPS
from review_plan import SEEDS
from review_blocks import V, FOLDS, REPEAT
from review_spatial import L
from source_protocol import SRC
from source_rank import DRAWS, DETS, METHODS

A = R / "24_report"


def source_checks():
    ref = {
        (r["detector"], int(r["seed"]), r["method"]): r
        for r in readrows(SRC / "by_seed.csv")
    }
    f = load(L / "val.npz")
    pool = load(SRC / "source.npz")
    index = {m: load(U / f"train_{m}_scores.npz") for m in DETS}
    all_data = defaultdict(list)
    n = 0
    for s in DRAWS:
        path = SRC / "rankings" / f"{s}.npz"
        verify(path.with_suffix(".done"))
        z = load(path)
        np.testing.assert_array_equal(f["ids"], z["ids"])
        pick = np.random.default_rng(s).permutation(len(pool["ids"]))[:1400]
        np.testing.assert_array_equal(pool["ids"][pick], z["fit"])
        check(not set(z["fit"]) & set(z["ids"]), "label leak")
        for m in DETS:
            g = f[m + "_gt"]
            p = f[m + "_pred"]
            h = f[m + "_tp"]
            target = 5 * h < (g + p)
            np.testing.assert_array_equal(target, f[m + "_low"])
            missed = (g > 0) & (p == 0)
            if s in SEEDS:
                np.testing.assert_array_equal(index[m][f"rank_gp_{s}"], z[m + "_gp11"])
                np.testing.assert_allclose(
                    index[m][f"gp_{s}"], z[m + "_estimated"], atol=1e-11, rtol=0
                )
            for method in METHODS:
                choice = np.argsort(z[m + "_" + method])[:2000]
                a = target[choice].mean()
                b = f[m + "_event"][choice].mean()
                c = missed[choice].sum() / missed.sum()
                if s in SEEDS:
                    r = ref[m, s, method]
                    np.testing.assert_allclose(
                        [a, b, c],
                        [
                            float(r[k])
                            for k in ("precision", "spatial_precision", "full_recall")
                        ],
                    )
                else:
                    for key, value in zip(
                        ("precision", "spatial_precision", "full_recall"), (a, b, c)
                    ):
                        all_data[m, method, key].append(value)
                n += 1
    compared = 0
    for r in readrows(SRC / "sensitivity.csv"):
        key = r["detector"], r["method"], r["metric"]
        if key in all_data:
            values = all_data[key]
            check(len(values) == 100, "missing sensitivity trial")
            np.testing.assert_allclose(
                [np.mean(values), *np.percentile(values, [5, 50, 95])],
                [float(r[k]) for k in ("mean", "p05", "median", "p95")],
            )
            compared += 1
    check(compared == 60 and n == 2060, "incomplete summary")
    return n


def feature_checks():
    stats = defaultdict(list)
    for i in range(FOLDS * REPEAT):
        path = OUT / "rotations" / f"{i:03d}.csv"
        verify(path.with_suffix(".done"))
        ref = {
            (r["detector"], r["seed"]): r
            for r in readrows(V / "rotations" / path.name)
            if r["acquisition"] == "random"
            and r["labels"] == "1400"
            and r["method"] == "gp18_event"
        }
        table = readrows(path)
        check(len(table) == 18, "missing fit")
        for item in table:
            m = item["detector"]
            if item["family"] == "full_18":
                other = ref[m, item["seed"]]
                check(
                    item["low_order"] == other["selected_idx_digest"], "different list"
                )
                np.testing.assert_allclose(
                    float(other["precision"]), float(item["precision"])
                )
            for key in (
                "mae",
                "precision",
                "recall",
                "miss_recall",
                "spatial_precision",
                "spatial_recall",
            ):
                stats[m, item["family"], key].append(float(item[key]))
    refs = readrows(OUT / "summary.csv")
    check(len(refs) == len(stats) == 36, "feature arms")
    for item in refs:
        vs = stats[item["detector"], item["family"], item["metric"]]
        check(len(vs) == 300, "missing refits")
        np.testing.assert_allclose(float(item["mean"]), np.mean(vs), atol=1e-12)
    out = []
    fixed = readrows(OUT / "fixed.csv")
    for case in sorted(set(r["case"] for r in fixed)):
        for family in GROUPS:
            sample = [r for r in fixed if r["case"] == case and r["family"] == family]
            check(len(sample) == 3, "fixed ablation missing")
            out.append(
                dict(
                    case=case,
                    family=family,
                    **{
                        k: np.mean([float(r[k]) for r in sample])
                        for k in (
                            "mae",
                            "precision",
                            "recall",
                            "miss_recall",
                            "spatial_precision",
                            "spatial_recall",
                        )
                    },
                )
            )
    check(len(out) == 15, "fixed cases")
    return out


def main():
    evidence = [A / "integrity.done", SRC / "eval.done", OUT / "summary.done"]
    for marker in evidence:
        verify(marker)
    n = source_checks()
    results = feature_checks()
    facts = dict(
        source_orders=n,
        feature_refits=1800,
        global_check=600,
        example_groups=len(results),
    )
    if (A / "audit.done").exists():
        verify(A / "audit.done")
        check(read(A / "audit.json") == facts, "audit drift")
    else:
        rows(A / "input_groups.csv", results)
        write(A / "audit.json", facts)
        seal(
            A / "audit.done",
            [A / "audit.json", A / "input_groups.csv", *evidence],
            unix=time.time(),
        )
    print(facts)


if __name__ == "__main__":
    main()
