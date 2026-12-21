"""Reproduce saved validation rankings with validation labels inaccessible."""

import sys

import numpy as np
from bddio import SEED, C, G, write
from evaluate import get_scores
from metrics import load
from rank import order
from refit import review, run_prior
from verify_results import verify_gp

from quality_estimation.spatial_gp import SpatialQualityGP


def deny_gt(event, args):
    if event != "open" or not isinstance(args[0], (str, bytes)):
        return
    name = str(args[0])
    if any(
        token in name
        for token in (
            "val_labels.npz",
            "val_meta.csv",
            "_truth.npz",
            "_ledger.csv",
            "/archives/",
            "_evaluated.done",
        )
    ):
        raise PermissionError("Ground truth cannot be used to reproduce the ranking")


def main():
    sys.addaudithook(deny_gt)
    for f in ("val_labels.npz", "val_meta.csv"):
        try:
            open(C.parent / "01_dataset" / f, "rb")
        except PermissionError:
            continue
        raise AssertionError("ground truth is visible")
    verify_gp()
    count = 0
    for group in ("bdd", "transfer"):
        z, o = get_scores(group)
        v = load(
            "val" if group == "bdd" else "transfer",
            ("x", "entropy") if group == "bdd" else ("x", "entropy", "env"),
        )
        np.testing.assert_array_equal(z["ids"], v["ids"])
        np.testing.assert_array_equal(o["Entropy"], order(z["ids"], -v["entropy"]))
        np.testing.assert_array_equal(
            o["Random"], np.random.default_rng(SEED).permutation(len(z["ids"]))
        )
        if group == "bdd":
            gp = SpatialQualityGP.load(G / "spatial1400_s42.npz")
            score = gp.predict_mean(v["x"])[:, 1:] @ [1, 0.25, 0.5]
            np.testing.assert_allclose(score, z["utility"], atol=1e-9)
            np.testing.assert_array_equal(o["Spatial"], order(z["ids"], -score))
        else:
            run_prior(v, review())
            np.testing.assert_array_equal(o["GP22"], order(z["ids"], z["gp"]))
        count += len(o)
    if (C / "refit_sealed.done").exists():
        z, o = get_scores("refit")
        for k, vv in o.items():
            gp = SpatialQualityGP.load(G / "morai_refit" / (k + ".npz"))
            pred = gp.predict_mean(v["x"]).ravel().clip(0, 1)
            np.testing.assert_allclose(pred, z[k], atol=1e-9)
            np.testing.assert_array_equal(vv, order(z["ids"], pred))
        count += len(o)
    write(
        C / "no_gt_replay.json",
        dict(
            ranks_reproduced=count,
            forbidden_reads_denied=True,
            validation_n=len(z["ids"]),
        ),
    )
    print("Replayed", count, "orders with validation label access denied.")


if __name__ == "__main__":
    main()
