"""Matched linear and complete-miss controls for the seven prediction summaries.
Post hoc comparisons only. The inputs, utility, label counts and review budgets are fixed.
"""

from collections import defaultdict
from pathlib import Path
import time
import numpy as np
from bddio import R, check, digest, read, readrows, rows, save, seal, sha, verify, write
from review_gp import infer, regress
from review_guard import floor_score, guard
from review_inputs import case_data, load
from review_modalities import GROUPS, OUT
from review_plan import Q, SEEDS
from review_robust import stats
from review_spatial import L, subset
from role_eval import average
from role_rank import order
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from source_protocol import SRC
from source_rank import DRAWS

DEST = R / "28_compact"
CASES = ("public_full", "b0_full", "public_val", "b0_val", "b0_fresh")
SPEC = dict(
    status="Post hoc controls following the feature ablation. No parameter search or detector change. Same photos already inspected.",
    question="Does a simple linear classifier with the same seven inputs explain the effect? Check complete lane misses separately.",
    cols=GROUPS["prediction_7"],
    methods="Same 7 inputs for low-IoU GP and logistic, with and without the existing probability mass rule. Compare temperature-free GP-IoU order and confidence on the same ID lists. Also compare geometry-targeted GP and logistic using the same seven inputs.",
    split="Exact 5 panels of 27_features and seeds 42-44, with 100 additional sensitivity draws per panel. Keep source-only and target calibration separate. All k=20%, low IoU<0.25. Each seed draws 1400 calibration photos. Undefined treated as no utility, excluded from numeric GP. No new detector labels.",
    decision="Report paired results including losses and exact order checks on all 15 ablation cells. No model promotion.",
)


def plan():
    DEST.mkdir(exist_ok=True)
    (DEST / "draws").mkdir(exist_ok=True)
    if (DEST / "plan.done").exists():
        verify(DEST / "plan.done")
        check(read(DEST / "design.json") == SPEC, "changed design")
        return
    verify(OUT / "fixed.done")
    write(DEST / "design.json", SPEC)
    seal(
        DEST / "plan.done",
        [OUT / "fixed.done", SRC / "eval.done", DEST / "design.json"],
        unix=time.time(),
    )


def panels():
    src = load(SRC / "source.npz")
    facts = load(L / "val.npz")
    with np.load(Q / "val_inputs.npz") as z:
        val = {k: z[k] for k in ("ids", "x_b0", "x_public")}
    out = {}
    for case in CASES:
        m = case.split("_")[0]
        if case.endswith("_full"):
            a, x, y, sp = [src[k] for k in ("ids", m + "_x", m + "_iou", m + "_event")]
            b = val["ids"]
            q = val["x_" + m]
            np.testing.assert_array_equal(b, facts["ids"])
            observed = {
                k: facts[m + "_" + k] for k in ("event", "low", "iou", "gt", "pred")
            }
        else:
            a, x, y, b, q = case_data(case)
            aa, tr = subset(case, True)
            np.testing.assert_array_equal(a, aa)
            sp = tr["event"]
            bb, observed = subset(case, False)
            np.testing.assert_array_equal(b, bb)
        check(not set(a) & set(b), "GP overlap")
        out[case] = (a, x, y, sp, b, q, observed)
    return out


def costs(x, y, sp, q, ids):
    cols = GROUPS["prediction_7"]
    a, b = x[:, cols].copy(), q[:, cols].copy()
    scale = StandardScaler()
    std = scale.fit_transform(a)
    test = scale.transform(b)
    mu = infer(regress(a, y, 7), b).clip(0, 1)
    cost = dict(confidence=q[:, 4], iou_gp7=mu)
    for target, name in [
        ((y < 0.25).astype(float), "low"),
        (sp.astype(float), "spatial"),
    ]:
        cost["gp7_" + name] = -infer(regress(a, target, 7), b)
        lr = LogisticRegression(C=1, max_iter=500).fit(std, target)
        check(lr.n_iter_[0] < 500, "incomplete fit")
        cost["logit7_" + name] = -lr.decision_function(test)
    ranks = {k: order(v, ids).astype(np.int16) for k, v in cost.items()}
    missed = (x[:, 11] == 0) & np.isfinite(y)
    t = floor_score(x[missed, 12])
    empty = q[:, 11] == 0
    for name in ("confidence", "gp7_low", "logit7_low"):
        ranks[name + "_mass90"] = guard(
            cost[name], ids, empty, empty & (q[:, 12] >= t)
        ).astype(np.int16)
    return mu, ranks


def score(ranks, mu, obs):
    k = len(mu) // 5
    low = obs["low"]
    spatial = obs["event"]
    missed = (obs["gt"] > 0) & (obs["pred"] == 0)
    for method, rank in ranks.items():
        ix = np.argsort(rank)[:k]
        check((rank <= k).sum() == k, "budget")
        yield dict(
            method=method,
            n=len(mu),
            budget=k,
            low_count=low.sum(),
            hits=low[ix].sum(),
            precision=low[ix].mean(),
            recall=low[ix].sum() / low.sum(),
            spatial_precision=spatial[ix].mean(),
            miss_total=missed.sum(),
            miss_recall=missed[ix].sum() / missed.sum(),
            empty_pairs=np.isnan(obs["iou"][ix]).sum(),
            order_sha=digest(ix.astype("<i4").tobytes()),
            mae=np.nanmean(abs(mu - obs["iou"])) if method == "iou_gp7" else np.nan,
        )


def summarize():
    if (DEST / "summary.done").exists():
        verify(DEST / "summary.done")
        return
    fixed, sens, paired = [], defaultdict(list), defaultdict(list)
    checks = {
        (r["case"], r["seed"]): r
        for r in readrows(OUT / "fixed.csv")
        if r["family"] == "prediction_7"
    }
    evidence = []
    for s in DRAWS:
        dst = DEST / "draws" / f"{s}.csv"
        verify(dst.with_suffix(".done"))
        evidence.append(dst.with_suffix(".done"))
        base = defaultdict(dict)
        for r in readrows(dst):
            case = r["case"]
            method = r["method"]
            base[case][method] = r
            if s in SEEDS:
                ref = checks[case, str(s)]
                if method in ("gp7_low", "gp7_spatial"):
                    check(
                        ref[method[4:] + "_order"] == r["order_sha"],
                        "ablation mismatch",
                    )
                if method == "iou_gp7":
                    np.testing.assert_allclose(
                        float(ref["mae"]), float(r["mae"]), atol=1e-12
                    )
                fixed.append(
                    {
                        k: (v if k in ("method", "case") else float(v))
                        for k, v in r.items()
                        if k != "order_sha"
                    }
                )
            else:
                for col in (
                    "precision",
                    "recall",
                    "miss_recall",
                    "spatial_precision",
                    "mae",
                ):
                    sens[case, method, col].append(float(r[col]))
        check(
            len(base) == 5 and all(len(v) == 9 for v in base.values()), "missing cells"
        )
        if s not in SEEDS:
            for case, t in base.items():
                for a, b in [
                    ("gp7_low", "logit7_low"),
                    ("gp7_low", "confidence"),
                    ("gp7_low_mass90", "gp7_low"),
                    ("gp7_low_mass90", "confidence_mass90"),
                    ("gp7_low_mass90", "logit7_low_mass90"),
                    ("gp7_spatial", "logit7_spatial"),
                ]:
                    for col in ("precision", "miss_recall", "spatial_precision"):
                        paired[case, a, b, col].append(
                            float(t[a][col]) - float(t[b][col])
                        )
    rows(DEST / "primary.csv", average(fixed, ("case", "method")))
    rows(DEST / "sensitivity.csv", stats(sens, ("case", "method", "metric")))
    rows(DEST / "paired.csv", stats(paired, ("case", "a", "b", "metric")))
    seal(
        DEST / "summary.done",
        [
            DEST / "plan.done",
            DEST / "primary.csv",
            DEST / "sensitivity.csv",
            DEST / "paired.csv",
            *evidence,
        ],
        matched_orders=30,
        unix=time.time(),
    )


def main():
    plan()
    inputs = panels()
    start = time.time()
    for i, seed in enumerate(DRAWS):
        dst = DEST / "draws" / f"{seed}.csv"
        marker = dst.with_suffix(".done")
        if marker.exists():
            check(verify(marker)["code"] == sha(Path(__file__)), "code drift")
            continue
        table = []
        paths = []
        for case, (a, x, y, sp, b, q, obs) in inputs.items():
            choice = np.random.default_rng(seed).permutation(len(a))[:1400]
            mu, ranks = costs(x[choice], y[choice], sp[choice], q, b)
            if seed in SEEDS:
                p = DEST / f"{case}_{seed}.npz"
                save(p, ids=b, fit=a[choice], estimated=mu, **ranks)
                paths.append(p)
            table.extend(dict(case=case, seed=seed, **v) for v in score(ranks, mu, obs))
        rows(dst, table)
        seal(marker, [dst, *paths], unix=time.time(), code=sha(Path(__file__)))
        print(
            i + 1, round(time.time() - start, 1), time.strftime("%H:%M:%S"), flush=True
        )
    summarize()


if __name__ == "__main__":
    main()
