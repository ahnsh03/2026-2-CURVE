"""Select fixed review lists with no evaluation targets, bind them to the locked plan."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from archive import check, read, sha
from dataset import raw_features, save_json, training
from designs import columns, expand, matrix
from sources import EVAL, FOUR, setup
from study import CUT, W, choose, factors, fit, original_selection, thresholds

SCRIPTS = (
    "designs.py",
    "measurements.py",
    "geometry.py",
    "blind.py",
    "dataset.py",
    "extract_features.py",
    "sources.py",
    "search.py",
    "refine.py",
    "freeze.py",
)


def code():
    return {name: sha(Path(__file__).with_name(name)) for name in SCRIPTS}


def digest_ids(ids):
    return hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()


def expected(source, m, d):
    if m != "GP3":
        return original_selection(source, m, d)
    root = source.extra / "selection"
    seal = read(root / "sealed.json")
    saved = read(root / "GP.json")
    digest = source.verify(m)["parent"]
    check(sha(root / "GP.json") == seal["GP"] and sha(root / "scores.npz") == seal["score_sha"], root)
    check(
        sha(source.tn_cfg) == seal["protocol"] == saved["protocol"] and saved["parent_sha"] == digest,
        root,
    )
    idx = np.asarray(saved["indices"])
    check(len(idx) == source.tn["budget"] == 2000, m)
    np.testing.assert_array_equal(d["ids"][idx], saved["ids"])
    with np.load(root / "scores.npz") as z:
        check(str(z["parent"]) == digest, m)
        np.testing.assert_array_equal(z["ids"], d["ids"])
        np.testing.assert_array_equal(z["group"], d["group"])
        np.testing.assert_allclose(z["mu"] - CUT[d["group"]], z["margin"], atol=1e-10)
        return idx, z["mu"], None, z["score"]


def score(gp, p, config):
    t0 = perf_counter()
    spec = config["spec"]
    check(list(expand(spec)) == config["columns"], spec)
    tx, cx, ex = (matrix(p[k]["cols"], spec) for k in ("fit", "cal", "eval"))
    t1 = perf_counter()
    model = fit(gp, tx, p["fit"]["y"], config["length"])
    t2 = perf_counter()
    cal, cov = model.predict(cx, observation=False)
    ref = np.sort(cal[:, 1:] @ W)
    sd = np.sqrt(np.maximum(cov[:, 0, 0] + model.noise_variance * model.y_scale_[0] ** 2, 1e-9))
    q = np.quantile((p["cal"]["y"][:, 0] - cal[:, 0].clip(0, 1)) / sd, [0.05, 0.95])
    t3 = perf_counter()
    pred = model.predict_mean(ex)
    t4 = perf_counter()
    d = p["eval"]
    ids = d["ids"]
    mu = pred[:, 0].clip(0, 1)
    order, percentile, gate = choose(ids, mu, pred[:, 1:], ref, d["group"], budget=len(ex))
    check(len(np.unique(order)) == len(ids) and np.isfinite(pred).all(), spec)
    return dict(
        order=order,
        selected=order[: len(ids) // 5],
        mu=mu,
        errors=pred[:, 1:],
        rank=percentile,
        reference=ref,
        interval=q,
        eligible=gate,
        active=len(model.selected_),
        length=model.length_,
        multiplier=model.length_multiplier,
        prepare_s=t1 - t0,
        fit_s=t2 - t1,
        cal_s=t3 - t2,
        inference_s=t4 - t3,
    )


def verify_original(source, m, result, original):
    idx, mu, spatial, percentile = original
    np.testing.assert_array_equal(result["selected"], idx)
    with np.load(source.root(m) / "selectors" / m / "calibration.npz") as z:
        for key in ("reference", "interval"):
            np.testing.assert_allclose(z[key], result[key], atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(result["mu"], mu, atol=1e-9, rtol=1e-9)
    np.testing.assert_array_equal(result["rank"], percentile)
    if spatial is not None:
        np.testing.assert_allclose(result["errors"], spatial, atol=1e-8, rtol=1e-8)
    return float(np.max(abs(result["mu"] - mu)))


def check_previous(source, work, m, name, z):
    prior = work.parent / "disagreement_20261219" / "selections"
    variant = {"old28": "G1-1", "base25": "G2-0", "old26": "G2-1", "old27NF": "G2-2"}.get(name)
    if m == "GP3" or variant is None or not prior.is_dir():
        return False
    path = prior / f"{m}-auto-{variant}.npz"
    lock = read(prior / ("expand.json" if variant == "G2-2" else "baseline.json"))
    check(sha(path) == lock["files"][path.name] and lock["protocol"] == source.digest, path)
    with np.load(path) as old:
        for key in ("selected", "rank"):
            np.testing.assert_array_equal(z[key], old[key])
        for key in ("mu", "errors", "reference", "interval"):
            np.testing.assert_allclose(z[key], old[key], atol=1e-8, rtol=0)
    return True


def receipts(work, m, role):
    files = []
    for r in ("GP_fit", "GP_cal", role):
        files.extend([work / "features" / f"{m}-{r}" / "complete.json", work / f"geometry-{m}-{r}.npz"])
    return {str(f.relative_to(work)): sha(f) for f in files}


def check_plan(source, work):
    plan = read(work / "plan.json")
    check(
        plan["code"] == code()
        and plan["protocol"] == source.digest
        and plan["tn_protocol"] == sha(source.tn_cfg),
        "plan",
    )
    return plan


def select(source, work, m):
    role = EVAL[m]
    plan = check_plan(source, work)
    out = work / "reviews" / role
    out.mkdir(exist_ok=True, parents=True)
    if (out / "seal.json").exists():
        verify(source, work, m)
        return
    gp, names, p = training(source, work, m, geometry=True)
    p["eval"], other = raw_features(source, work, m, role, geometry=True)
    check(names == other, m)
    original = expected(source, m, p["eval"])
    for part in p.values():
        part["cols"] = columns(part, names)
    ids = p["eval"]["ids"]
    seal = dict(
        plan=sha(work / "plan.json"),
        parent=source.verify(m)["parent"],
        features=receipts(work, m, role),
        ids=digest_ids(ids),
        files={},
        cutoffs={k: float(v) for k, v in thresholds(factors(p["fit"]["nf"])).items()},
    )
    for key, cfg in plan["recipes"].items():
        z = score(gp, p, cfg)
        if key == "old28":
            seal["max_mu_error"] = verify_original(source, m, z, original)
        previous = check_previous(source, work, m, key, z)
        dest = out / (key + ".npz")
        # Only complete, sealed lists are consumed. A partial run is recomputed.
        if dest.exists():
            with np.load(dest) as orig:
                for name, value in z.items():
                    if not name.endswith("_s"):
                        np.testing.assert_allclose(value, orig[name], atol=1e-10, rtol=1e-10)
        else:
            partial = dest.with_suffix(".partial")
            with partial.open("wb") as f:
                np.savez(f, **z)
            partial.replace(dest)
        seal["files"][key] = dict(
            previous_exact=previous, sha256=sha(dest), review_sha256=digest_ids(ids[z["selected"]])
        )
        print(role, key, len(z["selected"]), z["eligible"], flush=True)
    save_json(out / "seal.json", seal)
    verify(source, work, m)


def verify(source, work, m):
    plan = check_plan(source, work)
    role = EVAL[m]
    out = work / "reviews" / role
    seal = read(out / "seal.json")
    check(
        seal["plan"] == sha(work / "plan.json")
        and seal["parent"] == source.verify(m)["parent"]
        and seal["features"] == receipts(work, m, role)
        and list(seal["files"]) == list(plan["recipes"]),
        out,
    )
    ids = np.asarray([r["id"] for r in source.rows(role)])
    check(seal["ids"] == digest_ids(ids), m)
    for key, rec in seal["files"].items():
        f = out / (key + ".npz")
        check(sha(f) == rec["sha256"], f)
        with np.load(f) as z:
            np.testing.assert_array_equal(np.sort(z["order"]), np.arange(len(ids)))
            np.testing.assert_array_equal(z["order"][: len(ids) // 5], z["selected"])
            check(digest_ids(ids[z["selected"]]) == rec["review_sha256"], f)
    return seal


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=FOUR)
    source, work, args = setup(parser)
    for model in FOUR if args.model is None else (args.model,):
        select(source, work, model)
