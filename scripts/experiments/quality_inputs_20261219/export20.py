"""Export separate research GPs and verify their full predictions and review IDs after reloading."""

import argparse
from pathlib import Path

import numpy as np
from archive import check, read, sha
from blind import check_plan, digest_ids, verify
from dataset import csv_out, raw_features, save_json, training
from designs import columns, expand, matrix
from single20 import SPEC, transform, without_lane_contrast
from sources import EVAL, setup
from study import TARGETS, W, choose, fit

from quality_estimation.spatial_features import SpatialProfile
from quality_estimation.spatial_gp import SpatialQualityGP


def export(source, work, parent, variant="single"):
    plan = check_plan(source, work)
    role = EVAL[parent]
    seal = verify(source, work, parent)
    cfg = plan["recipes"][variant]
    spec = {"single": SPEC, "drop_P": SPEC.replace(" P ", " "), "with_NF": SPEC + " NF"}[variant]
    width = len(expand(spec))
    check(cfg["spec"] == spec and list(expand(spec)) == cfg["columns"], parent)
    original, names, p = training(source, work, parent)
    x = matrix(columns(p["fit"], names), spec)
    cx = matrix(columns(p["cal"], names), spec)
    folder = work / f"experimental_gp{width}" / parent
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "gp.npz"
    prof = SpatialProfile.load()
    if not path.exists():
        gp = fit(original, x, p["fit"]["y"], "auto")
        gp.feature_names_ = np.asarray(cfg["columns"])
        gp.profile_version_ = prof.version
        gp.regions_sha256_ = prof.regions_sha256
        gp.checkpoint_sha256_ = seal["parent"]
        gp.target_names_ = np.asarray(TARGETS)
        gp.save(path)
    gp = SpatialQualityGP.load(path)
    check(
        str(gp.checkpoint_sha256_) == seal["parent"]
        and gp.feature_names_.tolist() == cfg["columns"]
        and gp.n_features_in_ == width
        and str(gp.regions_sha256_) == prof.regions_sha256,
        path,
    )
    candidate, other = raw_features(source, work, parent, role)
    check(names == other, role)
    n = len(candidate["ids"])
    totals = candidate["new"].reshape(n, 9, -1)
    keys = [k.split(".")[1] for k in names[: totals.shape[2]]]
    values = transform(dict(zip(keys, totals.transpose(2, 0, 1), strict=True)))
    if variant == "drop_P":
        values = without_lane_contrast(values)
    if variant == "with_NF":
        values = np.column_stack((values, candidate["nf"]))
    np.testing.assert_array_equal(values, matrix(columns(candidate, names), spec))
    cal = folder / "calibration.npz"
    with np.load(work / "reviews" / role / (variant + ".npz")) as ref:
        reference = np.sort(gp.predict_mean(cx)[:, 1:] @ W)
        np.testing.assert_allclose(reference, ref["reference"], rtol=0, atol=1e-9)
        if not cal.exists():
            with cal.open("xb") as f:
                np.savez(f, reference=reference, interval=ref["interval"])
        prediction = gp.predict_mean(values)
        mu = prediction[:, 0].clip(0, 1)
        with np.load(cal) as stored:
            np.testing.assert_allclose(stored["reference"], reference, rtol=0, atol=1e-9)
            idx, rank, _ = choose(
                candidate["ids"], mu, prediction[:, 1:], stored["reference"], candidate["group"], n // 5
            )
        np.testing.assert_array_equal(rank, ref["rank"])
        np.testing.assert_array_equal(idx, ref["selected"])
        np.testing.assert_allclose(mu, ref["mu"], rtol=0, atol=1e-9)
        np.testing.assert_allclose(prediction[:, 1:], ref["errors"], rtol=0, atol=1e-9)
        diff = float(np.max(abs(mu - ref["mu"])))
    check(digest_ids(candidate["ids"][idx]) == seal["files"][variant]["review_sha256"], role)
    row = dict(
        parent=parent,
        role=role,
        frames=n,
        selected=len(idx),
        mu_max_abs=diff,
        model_sha256=sha(path),
        cal_sha256=sha(cal),
        checkpoint_sha256=seal["parent"],
        plan=seal["plan"],
    )
    meta = folder / "offline.json"
    if not meta.exists():
        save_json(
            meta,
            dict(usage=f"experimental {width}-column offline GP only", columns=cfg["columns"], **row),
        )
    check(read(meta)["model_sha256"] == row["model_sha256"], meta)
    print(role, n, len(idx), diff, flush=True)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--variant", choices=("single", "drop_P", "with_NF"), default="single")
    source, work, args = setup(parser)
    rows = [export(source, work, m, args.variant) for m in EVAL]
    args.report.mkdir(exist_ok=True, parents=True)
    csv_out(
        args.report
        / {"single": "export.csv", "drop_P": "export17.csv", "with_NF": "export22.csv"}[args.variant],
        rows,
    )
