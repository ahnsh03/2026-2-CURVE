"""Recreate research rankings from the saved GP and image-only statistics. No labels."""

from time import perf_counter

import numpy as np
from archive import check, read, sha
from dataset import csv_out, raw_features
from evaluate_locked import verified
from iou_cv import SpatialQualityGP, cli
from lock_lists import moments
from review_policy import Policy, order_by_policy, risk
from sources import EVAL, FOUR


def transform(new, names, nf, ordered):
    """Independent transform for the two leading 29- and 24-column inputs."""
    raw = dict(zip(names, new.astype(float).T, strict=True))
    a = {k.split(".")[1]: v for k, v in raw.items() if k.startswith("near.")}
    mass = a["mass"] + 16.0
    luma = a["gray"] / a["area"]
    x = {
        "near.luma": luma,
        "near.texture": np.log1p(100 * a["texture"] / a["area"]),
        "near.spread": np.sqrt(np.maximum(0, a["gray2"] / a["area"] - luma**2)),
        "N": nf[:, 0],
        "F": nf[:, 1],
        "near.strong": a["strong"] / mass,
        "near.weak": a["weak"] / mass,
        "near.paint": a["lane_contrast"] / mass,
        "near.edge": a["lane_edge"] / mass,
        "near.unsupported": np.sqrt(a["unsupported"] / mass),
        "near.log_uncovered": np.log1p(a["uncovered"] / 80),
        "near.log_missed_paint": np.log1p(a["missed_paint"] / 2),
        "near.log_stop": np.log1p(a["stop"] / 50),
        "near.thick": a["core"] / mass,
        "near.width": a["perimeter_x"] / mass,
        "near.slope": a["perimeter_y"] / mass,
    }
    for region in ("near", "far", "off", "left", "right", "middle", "bottom"):
        prefix = region + "."
        m = raw[prefix + "mass"]
        x[prefix + "log_mass"] = np.log1p(m / 80)
        if region in ("middle", "bottom", "near", "far"):
            x[prefix + "soft1"] = raw[prefix + "in1"] / (m + raw[prefix + "out1"] + 16.0)
        if region in ("middle", "bottom") and prefix + "light_dist" in ordered:
            added = raw[prefix + "light_added"]
            x[prefix + "light_dist"] = (added + raw[prefix + "light_lost"]) / (m + added + 16.0)
    return np.column_stack([x[k] for k in ordered])


def rank(gp, reference, x, ids, group, p):
    d = moments(gp, x)
    order = order_by_policy(dict(**d, tie=ids.argsort().argsort(), group=group), reference, p)
    return d, order


def reload_all(source, work, args):
    records = verified(source, work, args)
    cfg = read(args.report / "recipes.json")
    rows, diagnostics = [], []
    for m in FOUR:
        path = args.out / m
        model = SpatialQualityGP.load(path / "gp.npz")
        check(str(model.checkpoint_sha256_) == source.verify(m)["parent"], m)
        check(model.feature_names_.tolist() == cfg["stage3"]["columns"], m)
        with np.load(path / "calibration.npz") as z:
            ref = {k: z[k] for k in ("mean", "cov", "q")}
        for role in (EVAL[m], "fixed_test"):
            with np.load(path / f"{role}.npz") as z:
                ids = z["ids"]
                group = z["review_group"] if "review_group" in z else z["group"]
            if role == "fixed_test":
                with np.load(work / "features" / "fixed" / f"{m}.npz") as z:
                    vals, names, nf = z["new"], z["names"].tolist(), z["stats"][:, 2:]
                    np.testing.assert_array_equal(z["ids"], ids)
            else:
                data, names = raw_features(source, work, m, role)
                vals, nf = data["new"], data["nf"]
                np.testing.assert_array_equal(data["ids"], ids)
            x = transform(vals, names, nf, model.feature_names_.tolist())
            t0 = perf_counter()
            d, order = rank(model, ref, x, ids, group, Policy(**cfg["stage3"]["policy"]))
            elapsed = perf_counter() - t0
            tag = records[m, role]["stage3"]["moments"]
            with np.load(path / f"{role}-{tag}-moments.npz") as z:
                for name in ("mean", "cov", "sd"):
                    np.testing.assert_allclose(z[name], d[name], atol=1e-9, rtol=0)
                diff = np.max(abs(z["mean"] - d["mean"]))
            with np.load(path / f"{role}-stage3.npz") as z:
                np.testing.assert_array_equal(order, z["order"])
            rows.append(
                dict(
                    parent=m,
                    panel=role,
                    n=len(ids),
                    max_delta=diff,
                    seconds=elapsed,
                    gp=sha(path / "gp.npz"),
                    calibration=sha(path / "calibration.npz"),
                )
            )
            for key in (
                "stage2",
                "stage3",
                "threshold",
                "uncertainty",
                "no_uncertainty",
                "restore_weights",
                "restore_gate",
            ):
                p = Policy(**cfg[key]["policy"])
                bound = d["mean"][:, 0].clip(0, 1) - p.lower * np.sqrt(d["cov"][:, 0, 0])
                priority = risk(d["mean"], d["cov"], p)
                edge = np.max(risk(ref["mean"], ref["cov"], p))
                eligible = bound < p.cut[group]
                with np.load(path / f"{role}-{key}.npz") as z:
                    idx = z["order"][: len(ids) // 5]
                diagnostics.append(
                    dict(
                        parent=m,
                        panel=role,
                        model=key,
                        n=len(ids),
                        eligible=eligible.sum(),
                        outside_picked=(~eligible[idx]).sum(),
                        above_ref=(priority > edge).sum(),
                        above_ref_picked=(priority[idx] > edge).sum(),
                    )
                )
        print(m, "full reload verified", flush=True)
    csv_out(args.report / "reload.csv", rows)
    csv_out(args.report / "gate.csv", diagnostics)


if __name__ == "__main__":
    reload_all(*cli(__doc__))
