"""Supplemental, disjoint three-road test. Only exact inputs from the locked new recipes."""

import argparse
from pathlib import Path

import numpy as np
from archive import check, read, sha
from blind import check_plan, digest_ids, score
from dataset import archived_labels, csv_out, save_json, training
from designs import columns
from environment_fields import fixed_path, read_fixed
from scipy.stats import spearmanr
from sources import EVAL, FOUR, setup
from study import CUT

KEYS = (
    "single",
    "soft_rgb",
    "drop_LR",
    "drop_P",
    "hits_extra",
    "double",
    "multi",
    "with_D",
    "with_NF",
    "with_area",
    "soft_only",
    "small",
    "plus_flip",
    "plus_shift",
    "plus_light",
)


def fixed_data(source, outputs):
    rows = source.rows("fixed_test")
    ids = np.asarray([r["id"] for r in rows])
    for ro in ("GP_fit", "GP_cal", *EVAL.values()):
        other = source.rows(ro)
        for field in ("road", "pixel", "session", "id"):
            check(not {r[field] for r in rows} & {r[field] for r in other}, (ro, field))
    # The archived thresholds are checked without quality predictions or GT.
    directory = outputs / "lane_gt_40m_20261209/gp"
    ledger = {}
    thresholds = {}
    for f in sorted(directory.glob("*.npz")):
        ledger[f.name] = sha(f)
        with np.load(f) as z:
            for sid, cut in zip(z["ids"], z["review_threshold"], strict=True):
                check(sid not in thresholds and cut in CUT, sid)
                thresholds[sid] = cut
    check(set(ids) == set(thresholds) and len(ids) == 2160, directory)
    limits = np.asarray([thresholds[s] for s in ids])
    fields = read_fixed(outputs, ids)
    # The archived thresholds are a cross-check only: 0.70 maps to two groups.
    np.testing.assert_array_equal(fields["review_threshold"], limits)
    ledger["fixed_environment.npz"] = sha(fixed_path(outputs))
    return rows, ids, fields, ledger


def lock(source, work, outputs):
    plan = check_plan(source, work)
    rows, ids, fields, ledger = fixed_data(source, outputs)
    dst = work / "fixed-reviews"
    dst.mkdir(exist_ok=True)
    receipt = dict(
        plan=sha(work / "plan.json"),
        ids=digest_ids(ids),
        thresholds=ledger,
        script=sha(Path(__file__)),
        features={},
        reviews={},
    )
    for m in FOUR:
        gp, names, p = training(source, work, m)
        for d in p.values():
            d["cols"] = columns(d, names)
        f = work / "features/fixed" / (m + ".npz")
        receipt["features"][m] = sha(f)
        with np.load(f) as z:
            np.testing.assert_array_equal(ids, z["ids"])
            check(
                str(z["parent"]) == source.verify(m)["parent"]
                and names == z["names"].tolist()
                and str(z["role"]) == source.protocol["roles"]["fixed_test"]["sha256"],
                m,
            )
            nf = z["stats"][:, 2:]
            c = columns(dict(new=z["new"], nf=nf, x=np.empty((len(ids), 0))), names)
            c["x11"], c["x16"] = z["stats"][:, :2].astype(float).T
            c["x28"] = (nf[:, 0] - nf[:, 1]).astype(float)
        p["eval"] = dict(ids=ids, group=fields["review_group"], cols=c)
        for key in KEYS:
            cfg = plan["recipes"][key]
            check(set(cfg["columns"]).issubset(c) and cfg["length"] == "auto", key)
            value = score(gp, p, cfg)
            target = dst / f"{m}-{key}.npz"
            if not target.exists():
                with target.open("xb") as f:
                    np.savez(f, order=value["order"], mu=value["mu"])
            with np.load(target) as z:
                np.testing.assert_array_equal(z["order"], value["order"])
                np.testing.assert_allclose(z["mu"], value["mu"], atol=1e-9, rtol=0)
            receipt["reviews"][target.name] = dict(
                sha256=sha(target), review_sha256=digest_ids(ids[value["selected"]])
            )
        print("fixed", m, len(KEYS), "lists", flush=True)
    save_json(dst / "seal.json", receipt)


def evaluate(source, work, outputs, report):
    check_plan(source, work)
    rows, ids, fields, ledger = fixed_data(source, outputs)
    dst = work / "fixed-reviews"
    seal = read(dst / "seal.json")
    check(
        seal["plan"] == sha(work / "plan.json")
        and seal["ids"] == digest_ids(ids)
        and seal["thresholds"] == ledger
        and sha(Path(__file__)) == seal["script"],
        dst,
    )
    k = len(ids) // 5
    probe = []
    for m in FOUR:
        check(sha(work / "features/fixed" / (m + ".npz")) == seal["features"][m], m)
        for key in KEYS:
            f = dst / f"{m}-{key}.npz"
            expected = seal["reviews"][f.name]
            check(sha(f) == expected["sha256"], f)
            with np.load(f) as z:
                np.testing.assert_array_equal(np.sort(z["order"]), np.arange(len(ids)))
                check(digest_ids(ids[z["order"][:k]]) == expected["review_sha256"], f)
            probe.append(dict(parent=m, model=key, seal=sha(dst / "seal.json"), **expected))
    table = []
    for m in FOUR:
        y, _, flags = archived_labels(source, m, "fixed_test", len(rows))
        for key in KEYS:
            with np.load(dst / f"{m}-{key}.npz") as z:
                mu = z["mu"]
                picked = z["order"][:k]
            actual = y[:, 0]
            valid = np.isfinite(actual)
            err = mu[valid] - actual[valid]
            hits = flags["critical"][picked].sum()
            table.append(
                dict(
                    parent=m,
                    model=key,
                    n=len(rows),
                    defined=valid.sum(),
                    MAE=abs(err).mean(),
                    RMSE=np.sqrt(np.mean(err**2)),
                    spearman=spearmanr(actual[valid], mu[valid]).statistic,
                    critical=flags["critical"].sum(),
                    reviewed=k,
                    found=hits,
                    precision=hits / k,
                    recall=hits / flags["critical"].sum(),
                    near_fn=flags["near_fn"][picked].sum(),
                    near_fp=flags["near_fp"][picked].sum(),
                    off_fp=flags["off_fp"][picked].sum(),
                )
            )
    csv_out(report / "fixed_roads.csv", table)
    csv_out(report / "fixed_lists.csv", probe)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("stage", choices=("lock", "evaluate"))
    source, work, args = setup(parser)
    if args.stage == "lock":
        lock(source, work, args.outputs)
    else:
        evaluate(source, work, args.outputs, args.report)
