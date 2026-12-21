"""Replay frozen-encoder comparisons on the exact grouped splits of study 15."""

import time

import numpy as np
from bddio import check, rows, seal, verify
from context_eval import fit, rankings
from context_plan import J
from review_blocks import DETECTORS, FOLDS, REPEAT, V, rotation_data, slices
from review_guard import floor_score, metrics
from review_inputs import load
from review_plan import SEEDS, THRESHOLD


def main():
    verify(J / "eval.done")
    z, inputs = rotation_data()
    data = load(J / "features" / "val.npz")
    np.testing.assert_array_equal(data["ids"], z["ids"])
    dst = J / "rotations"
    dst.mkdir(exist_ok=True)
    markers = []
    for i in range(FOLDS * REPEAT):
        src = V / "rotations" / f"{i:03d}"
        file = dst / f"{i:03d}.csv"
        marker = file.with_suffix(".done")
        if marker.exists():
            verify(marker)
            markers.append(marker)
            continue
        if not src.with_suffix(".done").exists():
            break
        verify(src.with_suffix(".done"))
        picks = load(src.with_suffix(".npz"))
        tr, ev = slices(z, i // FOLDS, i % FOLDS)
        table = []
        for m in DETECTORS:
            x, y = inputs[m]
            c = data[m]
            a = x[ev]
            for seed in SEEDS:
                ix = picks[m + str(seed) + "_rnd"]
                check(np.isin(ix, tr).all(), "data leakage")
                scores, params = fit(x[ix], c[ix], y[ix], a, c[ev])
                cut = floor_score(x[ix, 12][(x[ix, 11] == 0) & np.isfinite(y[ix])])
                ranks, high = rankings(scores, z["ids"][ev], a, cut)
                yy = y[ev]
                hidden = high & (yy < THRESHOLD)
                for name, rank in ranks.items():
                    valid = rank <= len(ev) // 5
                    mae = (
                        np.nanmean(np.abs(scores[name] - yy))
                        if name == "gp23"
                        else np.nan
                    )
                    table.append(
                        dict(
                            detector=m,
                            seed=seed,
                            method=name,
                            pca_fraction=params["retained"],
                            mae=mae,
                            high_errors=hidden.sum(),
                            high_hits=(valid & hidden).sum(),
                            **metrics(yy, a[:, 11] == 0, rank),
                        )
                    )
        rows(file, table)
        seal(marker, [file, src.with_suffix(".done")], unix=time.time())
        markers.append(marker)
        print("context", i + 1, flush=True)
    if len(markers) == FOLDS * REPEAT and not (J / "repeat.done").exists():
        seal(J / "repeat.done", markers + [J / "eval.done"], unix=time.time())


if __name__ == "__main__":
    main()
