"""Rank official BDD val from BDD-train calibration only. This stage never needs val GT."""

import time
from pathlib import Path
import numpy as np
from bddio import R, check, save, seal, sha, verify
from medium_plan import HASHES, U
from medium_rank import ground
from metrics import score
from review_gp import infer, regress
from review_guard import floor_score, guard
from review_inputs import load
from review_plan import Q, SEEDS
from role_rank import order
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from source_protocol import SRC, REPLICATIONS, SPEC

DRAWS = (*SEEDS, *range(SPEC["first_seed"], SPEC["first_seed"] + REPLICATIONS))
DETS = ("public", "b0")
METHODS = (
    "confidence",
    "entropy",
    "gp11",
    "gp11_event",
    "gp18_event",
    "logit18",
    "gp18_spatial",
    "logistic_spatial",
    "confidence_mass90",
    "gp18_event_mass90",
)


def source():
    marker = SRC / "inputs.done"
    if marker.exists():
        verify(marker)
        return
    verify(SRC / "plan.done")
    fresh = SRC / "features" / "source.done"
    info = verify(fresh)
    check(info["weight"] == HASHES["public"], "model mismatch")
    verify(U / "features" / "gp.done")
    old = load(Q / "gp_inputs.npz")
    ids = old["ids"]
    gt = ground(ids, "gp")
    pos = 0
    x = []
    masks = {k: [] for k in DETS}
    for key in sorted(info["sha256"]):
        f = R / key
        b = load(f)
        prior = load(U / "features" / f.name)
        n = len(b["ids"])
        for part in (b, prior):
            np.testing.assert_array_equal(ids[pos : pos + n], part["ids"])
        np.testing.assert_array_equal(b["p_public"], prior["p_public"])
        np.testing.assert_allclose(
            b["x_public"][:, :11], prior["x_public"], atol=1e-10, rtol=0
        )
        x.append(b["x_public"])
        for m in DETS:
            masks[m].append(score(prior["p_" + m], gt[pos : pos + n]))
        pos += n
    check(pos == len(gt) == 5000, "incomplete sources")
    z = dict(ids=ids, b0_x=old["x_b0"], public_x=np.concatenate(x))
    for m in DETS:
        for k in ("event", "iou", "tp", "fp", "fn", "gt", "pred"):
            z[m + "_" + k] = np.concatenate([v[k] for v in masks[m]])
        np.testing.assert_array_equal(z[m + "_x"][:, 11], z[m + "_pred"] > 0)
    np.testing.assert_array_equal(
        old["t_b0"], np.column_stack([z["b0_" + s] for s in ("tp", "fp", "fn")])
    )
    save(SRC / "source.npz", **z)
    seal(
        marker,
        [fresh, SRC / "source.npz", SRC / "plan.done", U / "features" / "gp.done"],
        unix=time.time(),
    )


def evaluate(x, y, target, q, test):
    low = (y < 0.25).astype(float)
    mu = infer(regress(x, y, 11), q).clip(0, 1)
    costs = dict(
        confidence=q[:, 4],
        entropy=-q[:, 17],
        gp11=mu,
        gp11_event=-infer(regress(x, low, 11), q),
    )
    norms = StandardScaler()
    a = norms.fit_transform(x[:, :18])
    b = norms.transform(q[:, :18])
    for t, gpname, lname in [
        (low, "gp18_event", "logit18"),
        (target.astype(float), "gp18_spatial", "logistic_spatial"),
    ]:
        costs[gpname] = -infer(regress(x, t, 18), q)
        logit = LogisticRegression(C=1, max_iter=500).fit(a, t)
        check(logit.n_iter_[0] < 500, "did not converge")
        costs[lname] = -logit.decision_function(b)
    ranks = {k: order(v, test).astype(np.int16) for k, v in costs.items()}
    empty = q[:, 11] == 0
    miss = (x[:, 11] == 0) & np.isfinite(y)
    cut = floor_score(x[miss, 12])
    keep = empty & (q[:, 12] >= cut)
    for k in ("confidence", "gp18_event"):
        ranks[k + "_mass90"] = guard(costs[k], test, empty, keep).astype(np.int16)
    check(set(ranks) == set(METHODS), "arms")
    return dict(**ranks, estimated=mu, threshold=cut)


def main():
    source()
    folder = SRC / "rankings"
    folder.mkdir(exist_ok=True)
    train = load(SRC / "source.npz")
    with np.load(Q / "val_inputs.npz") as z:
        test = z["ids"]
        feats = {m: z["x_" + m] for m in DETS}
    check(len(test) == 10000 and not set(test) & set(train["ids"]), "test sample")
    references = {m: load(U / f"train_{m}_scores.npz") for m in DETS}
    for ref in references.values():
        np.testing.assert_array_equal(ref["ids"], test)
    files = []
    start = time.time()
    for i, s in enumerate(DRAWS):
        dst = folder / f"{s}.npz"
        marker = dst.with_suffix(".done")
        files.append(marker)
        if marker.exists():
            check(verify(marker)["code"] == sha(Path(__file__)), "code drift")
            continue
        pick = np.random.default_rng(s).permutation(5000)[:1400]
        out = dict(ids=test, fit=train["ids"][pick])
        for m in DETS:
            result = evaluate(
                train[m + "_x"][pick],
                train[m + "_iou"][pick],
                train[m + "_event"][pick],
                feats[m],
                test,
            )
            if s in SEEDS:
                np.testing.assert_allclose(
                    result["estimated"], references[m][f"gp_{s}"], rtol=0, atol=1e-11
                )
                np.testing.assert_array_equal(
                    result["gp11"], references[m][f"rank_gp_{s}"]
                )
            for key, v in result.items():
                out[m + "_" + key] = v
        save(dst, **out)
        seal(marker, [dst], unix=time.time(), code=sha(Path(__file__)))
        print(
            i + 1,
            s,
            round(time.time() - start, 1),
            time.strftime("%H:%M:%S"),
            flush=True,
        )
    if not (SRC / "rank.done").exists():
        seal(
            SRC / "rank.done",
            [SRC / "inputs.done", *files],
            unix=time.time(),
            reference_lists=6,
        )
    verify(SRC / "rank.done")


if __name__ == "__main__":
    main()
