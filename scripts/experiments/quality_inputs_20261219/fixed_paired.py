"""Fixed-test sensitivity with shared session draws across parents, plus experimental model reload."""

import argparse
from pathlib import Path

import numpy as np
from archive import check, read, sha
from assess import replicate
from blind import digest_ids
from dataset import archived_labels, csv_out
from fixed_check import fixed_data
from single20 import transform, without_lane_contrast
from sources import FOUR, setup
from study import choose

from quality_estimation.spatial_gp import SpatialQualityGP

KEYS = ("single", "drop_P", "drop_LR", "soft_rgb", "hits_extra", "with_D", "with_NF", "with_area")


def compare(source, work, outputs, report):
    folder = work / "fixed-reviews"
    seal = read(folder / "seal.json")
    rows, ids, fields, ledger = fixed_data(source, outputs)
    groups = fields["review_group"]
    check(
        seal["thresholds"] == ledger
        and seal["ids"] == digest_ids(ids)
        and seal["plan"] == sha(work / "plan.json"),
        "fixed",
    )
    session, inv, count = np.unique(
        [r["session"] for r in rows], return_inverse=True, return_counts=True
    )
    check(len(session) == 432 and (count == 5).all(), "session sizes")
    draws = np.random.default_rng(20261221).multinomial(432, np.full(432, 1 / 432), size=2000)
    weights = np.vstack([np.ones(432, dtype=np.int16), draws]).astype(np.int16)[:, inv]
    all_hits = []
    all_mae = []
    for m in FOUR:
        for k in KEYS:
            f = folder / f"{m}-{k}.npz"
            check(sha(f) == seal["reviews"][f.name]["sha256"], f)
        x = work / "features" / "fixed" / (m + ".npz")
        check(sha(x) == seal["features"][m], x)
        with np.load(x) as z:
            nf = z["stats"][:, 2:]
            raw = z["new"].reshape(len(ids), 9, -1)
            values = transform(
                {
                    name.split(".")[1]: v
                    for name, v in zip(z["names"][: raw.shape[2]], raw.transpose(2, 0, 1))
                }
            )
        for key, v in [
            ("single", values),
            ("drop_P", without_lane_contrast(values)),
            ("with_NF", np.column_stack((values, nf))),
        ]:
            root = work / f"experimental_gp{v.shape[1]}" / m
            gp = SpatialQualityGP.load(root / "gp.npz")
            check(str(gp.checkpoint_sha256_) == source.verify(m)["parent"], m)
            pred = gp.predict_mean(v)
            with np.load(root / "calibration.npz") as z:
                order, _, _ = choose(
                    ids, pred[:, 0].clip(0, 1), pred[:, 1:], z["reference"], groups, budget=len(ids)
                )
            with np.load(folder / f"{m}-{key}.npz") as z:
                np.testing.assert_array_equal(order, z["order"])
                np.testing.assert_allclose(pred[:, 0].clip(0, 1), z["mu"], rtol=0, atol=1e-9)
        y, _, flags = archived_labels(source, m, "fixed_test", len(ids))
        check(np.isfinite(y[:, 0]).all(), m)
        hits = []
        mae = []
        for key in KEYS:
            with np.load(folder / f"{m}-{key}.npz") as z:
                hits.append(
                    np.concatenate(
                        [
                            replicate(part, z["order"], flags["critical"], 432)
                            for part in np.array_split(weights, 25)
                        ]
                    )
                )
                mae.append(weights @ abs(z["mu"] - y[:, 0]) / len(ids))
        all_hits.append(np.column_stack(hits))
        all_mae.append(np.column_stack(mae))
    table = []
    for metric, arr in [("found", all_hits), ("MAE", all_mae)]:
        vals = np.mean(arr, axis=0)
        for j, k in enumerate(KEYS):
            diff = vals[:, j] - vals[:, 0]
            low, high = np.quantile(diff[1:], [0.025, 0.975])
            table.append(
                dict(
                    model=k,
                    metric=metric,
                    value=vals[0, j],
                    reference="single",
                    delta=diff[0],
                    p025=low,
                    p975=high,
                )
            )
    csv_out(report / "fixed_paired.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    source, work, args = setup(parser)
    compare(source, work, args.outputs, args.report)
