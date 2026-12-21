"""Do quality and spatial error objectives generalize across calibration draws?"""

import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from bddio import check, digest, read, readrows, rows, seal, sha, verify, write
from review_blocks import DETECTORS, FOLDS, REPEAT, V, rotation_data, slices
from review_gp import infer, regress
from review_inputs import load
from review_plan import SEEDS
from review_robust import stats
from review_spatial import L
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = L / "repeat"
SPEC = dict(
    scope="Post-hoc robustness of the fixed image-region proxy. Previous BDD val, no new driving sessions. Labels drawn identically to 15_reliability. No timing or weather used.",
    targets="Use the exact same 18 columns, compare GP and logistic fitted to the proxy. Keep confidence, full-pixel entropy and number of predicted lane pixels as non-trained controls. Compare GP11 IoU and GP18 low IoU with 15_reliability by ordered top IDs in every cell.",
    checks="Calculate precision within the exact 20% of all photos, and separately within 20% of photos with nonempty predictions. Record 5/10% on all photos. Count low IoU, spatial proxy, near FN/FP, off-region FP, complete misses and empty pairs. Average continuous quality is restricted to defined photos. The latter restriction never changes the ranking.",
    cost="1400 labels (undefined omitted from numeric IoU only). 20 layouts x 5 folds x 3 seeds. Only 10000 unique val rows per detector, not 300 independent tests.",
)


def setup():
    ROOT.mkdir(exist_ok=True)
    if (ROOT / "plan.done").exists():
        verify(ROOT / "plan.done")
        check(read(ROOT / "design.json") == SPEC, "changed repeat protocol")
        return
    verify(L / "summary.done")
    verify(V / "blocks.done")
    write(ROOT / "design.json", SPEC)
    seal(
        ROOT / "plan.done",
        [L / "summary.done", V / "blocks.done", ROOT / "design.json"],
        unix=time.time(),
    )


def predictions(x, y, spatial, ev, pick):
    a, b = x[pick], x[ev]
    t = spatial[pick].astype(float)
    scaler = StandardScaler()
    z = scaler.fit_transform(a[:, :18])
    logit = LogisticRegression(C=1, max_iter=500).fit(z, t)
    check(logit.n_iter_[0] < 500, "logistic fit")
    return dict(
        confidence=b[:, 4],
        entropy=-b[:, 17],
        gp11=np.clip(infer(regress(a, y[pick], 11), b), 0, 1),
        gp18_event=-infer(regress(a, (y[pick] < 0.25).astype(float), 18), b),
        gp18_spatial=-infer(regress(a, t, 18), b),
        logistic_spatial=-logit.decision_function(scaler.transform(b[:, :18])),
    )


def metrics(s, ix):
    n = len(ix)
    miss = (s["pred"] == 0) & (s["gt"] > 0)
    return dict(
        n=n,
        spatial=s["event"][ix].mean(),
        low=s["low"][ix].mean(),
        near_fn=s["near_fn"][ix].mean(),
        near_fp=s["near_fp"][ix].mean(),
        off_fp=s["off_fp"][ix].mean(),
        miss_hits=miss[ix].sum(),
        blank=np.isnan(s["iou"][ix]).sum(),
        selected_iou=np.nanmean(s["iou"][ix]),
        selected_f1=np.nanmean(s["f1"][ix]),
    )


def trial(i, z, data, facts):
    src = V / "rotations" / f"{i:03d}"
    verify(src.with_suffix(".done"))
    ref = {
        (r["detector"], int(r["seed"]), r["method"]): r["selected_idx_digest"]
        for r in readrows(src.with_suffix(".csv"))
        if r["acquisition"] == "random" and r["labels"] == "1400"
    }
    choices = load(src.with_suffix(".npz"))
    tr, ev = slices(z, *divmod(i, FOLDS))
    test = z["ids"][ev]
    rows_out = []
    for m in DETECTORS:
        x, y = data[m]
        sub = {
            k[len(m) + 1 :]: v[ev] for k, v in facts.items() if k.startswith(m + "_")
        }
        np.testing.assert_allclose(y[ev], sub["iou"], atol=0, rtol=0, equal_nan=True)
        np.testing.assert_array_equal(x[ev, 11], sub["pred"] > 0)
        for seed in SEEDS:
            pick = tr[np.random.default_rng(seed).permutation(len(tr))[:1400]]
            np.testing.assert_array_equal(pick, choices[m + str(seed) + "_rnd"])
            pred = predictions(x, y, facts[m + "_event"], ev, pick)
            pred["area"] = -sub["pred"]
            for method, cost in pred.items():
                order = np.lexsort((test, cost))
                sig = digest(order[:1600].astype("<i4").tobytes())
                if (m, seed, method) in ref:
                    check(sig == ref[m, seed, method], "different ranking")
                for scope, budget in (
                    ("all", 20),
                    ("nonempty", 20),
                    ("all", 10),
                    ("all", 5),
                ):
                    pool = order if scope == "all" else order[sub["pred"][order] > 0]
                    k = len(pool) * budget // 100
                    ix = pool[:k]
                    rows_out.append(
                        dict(
                            detector=m,
                            seed=seed,
                            method=method,
                            scope=scope,
                            percent=budget,
                            base_spatial=sub["event"][pool].mean(),
                            base_low=sub["low"][pool].mean(),
                            selected_sha=digest(ix.astype("<i4").tobytes()),
                            **metrics(sub, ix),
                        )
                    )
    return rows_out


def summarize():
    if (ROOT / "summary.done").exists():
        verify(ROOT / "summary.done")
        return
    agg, paired = defaultdict(list), defaultdict(list)
    markers = []
    for i in range(FOLDS * REPEAT):
        dst = ROOT / f"{i:03d}.csv"
        marker = dst.with_suffix(".done")
        verify(marker)
        markers.append(marker)
        cells = defaultdict(dict)
        for r in readrows(dst):
            key = r["detector"], r["scope"], r["percent"]
            m = r["method"]
            cells[key, r["seed"]][m] = r
            for metric in (
                "base_spatial",
                "base_low",
                "spatial",
                "low",
                "near_fn",
                "near_fp",
                "off_fp",
                "miss_hits",
                "blank",
                "selected_iou",
                "selected_f1",
            ):
                agg[(*key, m, metric)].append(float(r[metric]))
        check(len(cells) == 24, "missing evaluation")
        for (key, seed), ref in cells.items():
            check(len(ref) == 7, "missing arms")
            for method, r in ref.items():
                for metric in ("spatial", "low", "selected_iou", "selected_f1"):
                    paired[(*key, method, metric)].append(
                        float(ref["gp18_spatial"][metric]) - float(r[metric])
                    )
    fields = ("detector", "scope", "percent", "method", "metric")
    rows(ROOT / "summary.csv", stats(agg, fields))
    rows(ROOT / "gp18_spatial_minus.csv", stats(paired, fields))
    seal(
        ROOT / "summary.done",
        [
            ROOT / "summary.csv",
            ROOT / "gp18_spatial_minus.csv",
            ROOT / "plan.done",
            *markers,
        ],
        recovered_original_rankings=FOLDS * REPEAT * len(SEEDS) * len(DETECTORS) * 4,
        unix=time.time(),
    )


def main():
    setup()
    z, data = rotation_data()
    facts = load(L / "val.npz")
    np.testing.assert_array_equal(facts["ids"], z["ids"])
    start = time.time()
    for i in range(FOLDS * REPEAT):
        dst = ROOT / f"{i:03d}.csv"
        marker = dst.with_suffix(".done")
        if marker.exists():
            check(verify(marker)["code"] == sha(Path(__file__)), "source changed")
            continue
        results = trial(i, z, data, facts)
        rows(dst, results)
        seal(marker, [dst], code=sha(Path(__file__)), unix=time.time())
        print(
            i + 1, round(time.time() - start, 1), time.strftime("%H:%M:%S"), flush=True
        )
    summarize()


if __name__ == "__main__":
    main()
