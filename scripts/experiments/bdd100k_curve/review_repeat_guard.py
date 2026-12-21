"""Rotate the full-miss rule over matched unseen ID-prefix blocks."""

import time

import numpy as np
from bddio import check, readrows, rows, seal, verify
from review_blocks import DETECTORS, FOLDS, REPEAT, V, evaluate, rotation_data, slices
from review_gp import infer, regress
from review_guard import W, decisions, metrics, rules
from review_inputs import load
from review_plan import SEEDS
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROTATIONS = FOLDS * REPEAT


def run():
    verify(W / "eval.done")
    z, inputs = rotation_data()
    dest = W / "rotations"
    dest.mkdir(exist_ok=True)
    markers = []
    for i in range(ROTATIONS):
        src = V / "rotations" / f"{i:03d}"
        dst = dest / f"{i:03d}.csv"
        marker = dst.with_suffix(".done")
        if marker.exists():
            verify(marker)
            markers.append(marker)
            continue
        if not src.with_suffix(".done").exists():
            break
        verify(src.with_suffix(".done"))
        picks = load(src.with_suffix(".npz"))
        ref = {
            (r["detector"], int(r["seed"]), r["method"]): r["selected_idx_digest"]
            for r in readrows(src.with_suffix(".csv"))
            if r["labels"] == "1400" and r["acquisition"] == "random"
        }
        tr, ev = slices(z, i // FOLDS, i % FOLDS)
        test = z["ids"][ev]
        results = []
        for m in DETECTORS:
            x, y = inputs[m]
            for seed in SEEDS:
                pick = picks[m + str(seed) + "_rnd"]
                check(np.isin(pick, tr).all() and len(pick) == 1400, "fit label leak")
                a, t, q = x[pick], y[pick], x[ev]
                flags, meta = rules(a, t, q)
                gp = regress(a, (t < 0.25).astype(float), 18)
                std = StandardScaler()
                logit = LogisticRegression(C=1, max_iter=500).fit(
                    std.fit_transform(a[:, :18]), t < 0.25
                )
                cost = {
                    "gp18_event": -infer(gp, q),
                    "confidence": q[:, 4],
                    "logit18": -logit.decision_function(std.transform(q[:, :18])),
                }
                ranks = decisions(test, q, cost, flags)
                for n, c in cost.items():
                    check(
                        evaluate(c, y[ev], test, False)["selected_idx_digest"]
                        == ref[m, seed, n],
                        "different unguarded selection",
                    )
                for name, rank in ranks.items():
                    results.append(
                        dict(
                            detector=m,
                            seed=seed,
                            method=name,
                            **meta,
                            **metrics(y[ev], q[:, 11] == 0, rank),
                        )
                    )
        rows(dst, results)
        seal(marker, [dst, src.with_suffix(".done")], unix=time.time())
        markers.append(marker)
        print("guard", i + 1, flush=True)
    if len(markers) == ROTATIONS and not (W / "repeat.done").exists():
        seal(W / "repeat.done", markers + [W / "eval.done"], unix=time.time())


if __name__ == "__main__":
    run()
