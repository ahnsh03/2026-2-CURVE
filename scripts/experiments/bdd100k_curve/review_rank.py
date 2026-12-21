"""Seal all main scores and selected lists without reading any new evaluation labels."""

import time
from pathlib import Path

import numpy as np
from bddio import check, rows, save, seal, sha, verify
from medium_plan import U
from review_gp import calculate, direct, fit_all
from review_inputs import case_data, load
from review_plan import CASES, DIRECT, FITTED, FRESH, SEEDS, Q
from role_rank import order


def key(m, s):
    return m if m in DIRECT else f"{m}_{s}"


def cases(case):
    return ["gp", FRESH] if case == "b0_fresh" else ["val"]


def rank_case(case):
    marker = Q / (case + "_rank.done")
    if marker.exists():
        verify(marker)
        return
    for split in cases(case):
        verify(Q / (split + "_inputs.done"))
    ids, xt, y, test, xv = case_data(case)
    detector = case.split("_")[0]
    reference = load(
        U
        / (("train" if case == "b0_fresh" else "cal") + "_" + detector + "_scores.npz")
    )
    if case != "b0_fresh":
        np.testing.assert_array_equal(reference["ids"], test)
    scores = direct(xv)
    paths = []
    for seed in SEEDS:
        now = time.time()
        pick = np.random.default_rng(seed).permutation(len(ids))[:1400]
        fits = fit_all(xt[pick], y[pick])
        dst = Q / f"{case}_{seed}_fit.npz"
        arrays = {
            method + "__" + name: value
            for method, f in fits.items()
            for name, value in f.items()
        }
        save(dst, ids=ids[pick], pick=pick, y=y[pick], **arrays)
        paths.append(dst)
        values = calculate(fits, xv)
        check(set(values) == set(FITTED) | {"latent_sd"}, "missing models")
        if case != "b0_fresh":
            np.testing.assert_allclose(
                values["gp11"], reference[f"gp_{seed}"], atol=1e-11, rtol=0
            )
        for m, v in values.items():
            scores[key(m, seed)] = v
        print(case, seed, "elapsed", round(time.time() - now, 2), flush=True)
    ranks = {
        "rank_" + k: order(v, test)
        for k, v in scores.items()
        if not k.startswith("latent_sd")
    }
    dst = Q / (case + "_scores.npz")
    save(dst, ids=test, **scores, **ranks)
    paths.append(dst)
    dst = Q / (case + "_lists.csv")

    def lists():
        for name, r in ranks.items():
            col = name.removeprefix("rank_")
            for i in np.argsort(r)[: len(r) // 5]:
                yield dict(method=col, id=test[i], rank=int(r[i]), cost=scores[col][i])

    rows(dst, lists())
    paths.append(dst)
    sources = [Path(__file__), Path(__file__).with_name("review_gp.py")]
    seal(
        marker,
        paths + [Q / (s + "_inputs.done") for s in cases(case)],
        code={s.name: sha(s) for s in sources},
        unix=time.time(),
    )


if __name__ == "__main__":
    for case in CASES:
        rank_case(case)
