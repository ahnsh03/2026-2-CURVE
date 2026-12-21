"""Matched, train-only PCA of frozen encoder channels. Keep numeric and event outputs separate."""

import time
from pathlib import Path

import numpy as np
from bddio import R, check, digest, rows, save, seal, sha, verify
from context_plan import J
from medium_rank import overlap
from review_gp import infer, regress
from review_guard import floor_score, guard, metrics
from review_inputs import case_data, load
from review_plan import CASES, FRESH, SEEDS, THRESHOLD, Q
from review_rank import key
from role_eval import average
from role_rank import order
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BASE = ("gp11", "gp18_event", "logit18")


def features():
    paths = []
    for split in ("gp", "val", FRESH):
        marker = J / "features" / (split + ".done")
        meta = verify(marker)
        check(
            meta["code"] == sha(Path(__file__).with_name("context_extract.py")),
            "source drift",
        )
        paths.append(marker)
        z = load(J / "features" / (split + ".npz"))
        start = 0
        for rel in sorted(verify(Q / "features" / (split + ".done"))["sha256"]):
            with np.load(R / rel) as orig:
                stop = start + len(orig["ids"])
                np.testing.assert_array_equal(z["ids"][start:stop], orig["ids"])
                for m in ("b0", "public") if split == "val" else ("b0",):
                    hashes = np.array(
                        [digest(a.tobytes()) for a in orig["p_" + m]], dtype="S64"
                    )
                    np.testing.assert_array_equal(z[m + "_sha"][start:stop], hashes)
                start = stop
        check(start == len(z["ids"]), "feature count")
    if not (J / "verified.done").exists():
        seal(J / "verified.done", paths + [J / "plan.done"], unix=time.time(), n=37960)


def describe(x, c, xv, cv):
    norm = StandardScaler()
    train = norm.fit_transform(c.astype(float))
    values, vecs = np.linalg.eigh(train.T @ train)
    basis = vecs[:, ::-1][:, :12]
    pc = train @ basis
    test = (cv.astype(float) - norm.mean_) / norm.scale_ @ basis
    # Only the PCA-compressed block is appended; never raw validation moments.
    cols = np.column_stack([x[:, :11], pc])
    query = np.column_stack([xv[:, :11], test])
    full = np.column_stack([x[:, :18], pc])
    fv = np.column_stack([xv[:, :18], test])
    meta = dict(
        center=norm.mean_,
        scale=norm.scale_,
        basis=basis,
        retained=values[-12:].sum() / values.sum(),
    )
    return cols, query, full, fv, meta


def fit(x, c, y, xv, cv):
    small, q, full, fv, meta = describe(x, c, xv, cv)
    iou = regress(small, y, 23)
    low = (y < THRESHOLD).astype(float)
    evt = regress(full, low, 30)
    norm = StandardScaler()
    reg = LogisticRegression(C=1.0, max_iter=500).fit(norm.fit_transform(full), low)
    check(reg.n_iter_[0] < 500, "convergence")
    out = dict(
        gp23=infer(iou, q).clip(0, 1),
        gp30_event=-infer(evt, fv),
        logit30=-reg.decision_function(norm.transform(fv)),
    )
    params = {
        **meta,
        **{"iou_" + k: v for k, v in iou.items()},
        **{"event_" + k: v for k, v in evt.items()},
        "logit_center": norm.mean_,
        "logit_scale": norm.scale_,
        "coef": reg.coef_[0],
        "intercept": reg.intercept_[0],
    }
    return out, params


def rankings(cost, ids, x, cut):
    empty = x[:, 11] == 0
    keep = empty & (x[:, 12] >= cut)
    high = order(-x[:, 4], ids) <= len(ids) // 4
    result = {}
    for method, c in cost.items():
        main = order(c, ids)
        result[method] = main
        result[method + "_mass90"] = guard(c, ids, empty, keep)
        # Replace 10% of the budget, never add another list. Avoid double counting.
        k = len(ids) // 5
        h = k // 10
        high_ix = np.flatnonzero(high)
        preferred = high_ix[np.argsort(main[high_ix])[:h]]
        rank = np.empty(len(ids), int)
        rank[preferred] = np.arange(1, h + 1)
        rest = np.ones(len(ids), bool)
        rest[preferred] = False
        rank[rest] = h + np.argsort(np.argsort(main[rest])) + 1
        result[method + "_high10"] = rank
    return result, high


def inputs(case):
    m = case.split("_")[0]
    ids, x, y, test, xv = case_data(case)
    folder = "gp" if case == "b0_fresh" else "val"
    dst = FRESH if case == "b0_fresh" else "val"

    def block(s, keep):
        f = load(J / "features" / (s + ".npz"))
        positions = {v: j for j, v in enumerate(f["ids"])}
        return f[m][[positions[v] for v in keep]]

    return ids, x, y, test, xv, block(folder, ids), block(dst, test)


def rank_cases():
    if (J / "rank.done").exists():
        verify(J / "rank.done")
        return
    features()
    paths = []
    for case in CASES:
        ids, x, y, test, xv, c, cv = inputs(case)
        original = load(Q / f"{case}_scores.npz")
        np.testing.assert_array_equal(original["ids"], test)
        for seed in SEEDS:
            p = np.random.default_rng(seed).permutation(len(y))[:1400]
            out, params = fit(x[p], c[p], y[p], xv, cv)
            out.update({n: original[key(n, seed)] for n in BASE})
            cut = floor_score(x[p, 12][(x[p, 11] == 0) & np.isfinite(y[p])])
            ranks, high = rankings(out, test, xv, cut)
            w = J / f"{case}_{seed}_model.npz"
            v = J / f"{case}_{seed}_scores.npz"
            save(w, ids=ids[p], **params)
            save(
                v,
                ids=test,
                high=high,
                **out,
                **{"rank_" + k: a for k, a in ranks.items()},
            )
            paths.extend([w, v])
        print("frozen", case, flush=True)
    seal(
        J / "rank.done",
        paths + [J / "verified.done"],
        unix=time.time(),
        code=sha(Path(__file__)),
    )


def main():
    rank_cases()
    if (J / "eval.done").exists():
        verify(J / "eval.done")
        return
    results = []
    for case in CASES:
        truth = load(Q / f"{case}_truth.npz")
        y = overlap(truth["t"])
        empty = truth["t"][:, :2].sum(1) == 0
        for seed in SEEDS:
            z = load(J / f"{case}_{seed}_scores.npz")
            np.testing.assert_array_equal(z["ids"], truth["ids"])
            high = z["high"] & (y < THRESHOLD)
            var = float(load(J / f"{case}_{seed}_model.npz")["retained"])
            for k, r in z.items():
                if not k.startswith("rank_"):
                    continue
                name = k[5:]
                b = len(y) // 5
                hit = high & (r <= b)
                mae = (
                    np.nanmean(abs(z[name] - y)) if name in ("gp11", "gp23") else np.nan
                )
                results.append(
                    dict(
                        case=case,
                        method=name,
                        seed=seed,
                        mae=mae,
                        pca_fraction=var,
                        high_errors=high.sum(),
                        high_hits=hit.sum(),
                        **metrics(y, empty, r),
                    )
                )
    rows(J / "by_seed.csv", results)
    rows(J / "comparison.csv", average(results, ("case", "method")))
    seal(
        J / "eval.done",
        [J / "by_seed.csv", J / "comparison.csv", J / "rank.done"],
        unix=time.time(),
    )
    print("rows", len(results), flush=True)


if __name__ == "__main__":
    main()
