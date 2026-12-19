"""Rank all candidate sets and seal all predictions before opening evaluation labels."""

import csv
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from archive import check, read, sha
from blind import digest_ids, expected
from dataset import csv_out, raw_features, save_json, split_audit, training
from fixed_check import fixed_data
from environment_fields import FIELDS, from_rgb
from geometry import mask_stats
from iou_cv import BASE, SpatialQualityGP, cli, expand, feature_map, matrix, views
from review_policy import DEFAULT, Policy, order_by_policy
from sources import EVAL, FOUR
from study import TARGETS, cases, factors, thresholds
from tune_gp import groups

PRIOR = (
    "old28",
    "base25",
    "single",
    "drop_P",
    "drop_LR",
    "soft_rgb",
    "with_D",
    "with_NF",
    "with_area",
    "append",
    "double",
    "multi",
)


def recipes(report, work):
    model, policy = read(report / "model.json"), read(report / "policy.json")
    check(model["shortlist"] == sha(report / "shortlist.json"), "shortlist")
    check(policy["model"] == sha(report / "model.json"), "frozen GP")
    old = read(work / "plan.json")["recipes"]
    out = {}

    def add(k, spec, params=BASE, policy=DEFAULT):
        out[k] = dict(
            spec=spec,
            columns=list(expand(spec)),
            params=params,
            policy=vars(policy),
            passes=1 + len(views(spec)),
        )

    for name in PRIOR:
        add(name, old[name]["spec"])
        check(out[name]["columns"] == old[name]["columns"] and old[name]["length"] == "auto", name)
    with (report / "features.csv").open() as stream:
        board = list(csv.DictReader(stream))
    add("cv_single", next(x["spec"] for x in board if x["passes"] == "1"))
    add("cv_first", board[0]["spec"])
    for i, cfg in enumerate(model["candidates"]):
        add(f"hp{i + 1}", cfg["spec"], cfg["params"])
    sel = model["selected"]
    add("stage1", sel["spec"])
    for name, values in policy["variants"].items():
        add(name, sel["spec"], sel["params"], Policy(**values))
    final = Policy(**policy["variants"]["stage3"])
    for i, cfg in enumerate(model["candidates"]):
        if cfg != sel:
            add(f"hp{i + 1}_policy", cfg["spec"], cfg["params"], final)
    for key in ("with_NF", "single"):
        add(key + "_policy", old[key]["spec"], BASE, final)
    add("no_bonus", sel["spec"], sel["params"], replace(final, bonus=0.0))
    add("no_uncertainty", sel["spec"], sel["params"], replace(final, bonus=0.0, lower=0.0))
    add(
        "restore_weights", sel["spec"], sel["params"], replace(final, far=DEFAULT.far, off=DEFAULT.off)
    )
    add(
        "restore_gate",
        sel["spec"],
        sel["params"],
        replace(final, center=DEFAULT.center, gap=DEFAULT.gap),
    )
    # Matched ablations only. Neither the hyperparameters nor policy can be reselected.
    parts = sel["spec"].split()
    if "NF" in parts:
        for name, block in [("no_nf", ""), ("only_d", "D"), ("md", "MD"), ("area", "NF drive")]:
            alt = " ".join(block if p == "NF" else p for p in parts)
            alt = " ".join(alt.split())
            params = dict(sel["params"])
            if params.get("feature_groups") is not None:
                params["feature_groups"] = groups(alt)
            add(name, alt, params, final)
    return out


def fixed_cols(source, work, m, ids, names, need_geom):
    path = work / "features/fixed" / f"{m}.npz"
    with np.load(path) as z:
        np.testing.assert_array_equal(ids, z["ids"])
        check(
            str(z["parent"]) == source.verify(m)["parent"]
            and z["names"].tolist() == names
            and str(z["role"]) == source.protocol["roles"]["fixed_test"]["sha256"],
            path,
        )
        nf = z["stats"][:, 2:]
        d = dict(new=z["new"], nf=nf, x=np.empty((len(ids), 0)))
        if need_geom:
            geom = []
            for off in range(0, len(ids), 128):
                with np.load(source.prediction(m, "fixed_test", off)) as pred:
                    check(str(pred["parent"]) == str(z["parent"]), off)
                    geom.extend(map(mask_stats, pred["pred"]))
            d["geom"] = np.asarray(geom)
        cols = feature_map(d, names)
        cols["x11"], cols["x16"] = z["stats"][:, :2].astype(float).T
        cols["x28"] = (nf[:, 0] - nf[:, 1]).astype(float)
    return cols, nf


def moments(gp, x):
    mean, cov = gp.predict(x, observation=False)
    check(np.isfinite(mean).all() and np.isfinite(cov).all(), "GP prediction")
    sd = np.sqrt(np.maximum(cov[:, 0, 0] + gp.noise_variance * gp.y_scale_[0] ** 2, 1e-12))
    return dict(mean=mean, cov=cov, sd=sd)


def write(path, **arrays):
    with path.open("xb") as stream:
        np.savez(stream, **arrays)


def store_model(out, gp, cols, parent, ref, q, x, pred):
    gp.checkpoint_sha256_ = parent
    gp.feature_names_ = np.asarray(cols)
    gp.target_names_ = np.asarray(TARGETS)
    path = out / "gp.npz"
    check(not path.exists(), path)
    gp.save(path)
    reloaded = SpatialQualityGP.load(path)
    np.testing.assert_allclose(reloaded.predict_mean(x), pred["mean"], rtol=0, atol=1e-10)
    write(out / "calibration.npz", **ref, q=q)
    return sha(path)


def prior_check(work, m, role, key, pred, order):
    if key not in PRIOR:
        return
    if role == "fixed_test":
        path = work / "fixed-reviews" / f"{m}-{key}.npz"
        check(sha(path) == read(path.parent / "seal.json")["reviews"][path.name]["sha256"], path)
    else:
        path = work / "reviews" / role / f"{key}.npz"
        check(sha(path) == read(path.parent / "seal.json")["files"][key]["sha256"], path)
    with np.load(path) as old:
        np.testing.assert_allclose(old["mu"], pred["mean"][:, 0].clip(0, 1), atol=1e-9, rtol=0)
        np.testing.assert_array_equal(old["order"], order)


def lock_parent(source, work, m, fixed, recipes_, root):
    role = EVAL[m]
    folder = root / m
    folder.mkdir()
    _, ids, fields, _ = fixed
    parent = source.verify(m)["parent"]
    _, names, p = training(source, work, m, geometry=True)
    candidate, other = raw_features(source, work, m, role, geometry=True)
    check(names == other, role)
    original, mu, _, _ = expected(source, m, candidate)
    for d in (*p.values(), candidate):
        d["cols"] = feature_map(d, names)
    geom = any(
        k.startswith("mask.")
        for key, cfg in recipes_.items()
        if key not in PRIOR
        for k in cfg["columns"]
    )
    cols, nf = fixed_cols(source, work, m, ids, names, geom)
    candidate.update(from_rgb(candidate["env"]))
    np.testing.assert_array_equal(candidate["review_group"], candidate["group"])
    panels = {role: candidate, "fixed_test": dict(ids=ids, group=fields["review_group"], cols=cols, nf=nf, **fields)}
    records = []
    cache = {}
    limits = thresholds(factors(p["fit"]["nf"]))
    for name, d in panels.items():
        d["tie"] = d["ids"].argsort().argsort()
        write(
            folder / f"{name}.npz",
            ids=d["ids"],
            **{k: d[k] for k in FIELDS},
            case=cases(factors(d["nf"]), limits),
        )
    for key, cfg in recipes_.items():
        spec, params = cfg["spec"], cfg["params"]
        token = (spec, str(sorted(params.items())))
        if token not in cache:
            t0 = perf_counter()
            tr = matrix(p["fit"]["cols"], spec)
            gp = SpatialQualityGP(**params).fit(tr, p["fit"]["y"])
            t1 = perf_counter()
            ref = moments(gp, matrix(p["cal"]["cols"], spec))
            q = np.quantile(abs(p["cal"]["y"][:, 0] - ref["mean"][:, 0].clip(0, 1)) / ref["sd"], 0.9)
            t2 = perf_counter()
            preds = {}
            for name, d in panels.items():
                if not set(cfg["columns"]) <= set(d["cols"]):
                    check(name == "fixed_test" and key in ("old28", "base25", "append"), (name, key))
                    continue
                start = perf_counter()
                x = matrix(d["cols"], spec)
                z = moments(gp, x)
                elapsed = perf_counter() - start
                write(folder / f"{name}-{key}-moments.npz", **z, q=q)
                preds[name] = (z, elapsed)
            cache[token] = (gp, ref, q, preds, key, t1 - t0, t2 - t1)
        gp, ref, q, preds, tag, fit_s, cal_s = cache[token]
        for name, (pred, elapsed) in preds.items():
            d = panels[name]
            ids = d["ids"]
            t3 = perf_counter()
            order = order_by_policy(
                dict(**pred, group=d["group"], tie=d["tie"]), ref, Policy(**cfg["policy"])
            )
            sort_s = perf_counter() - t3
            np.testing.assert_array_equal(np.sort(order), np.arange(len(ids)))
            prior_check(work, m, name, key, pred, order)
            if key == "old28":
                np.testing.assert_allclose(pred["mean"][:, 0].clip(0, 1), mu, atol=1e-9, rtol=0)
                np.testing.assert_array_equal(order[: len(order) // 5], original)
            if key == "stage3" and name == role:
                store_model(folder, gp, cfg["columns"], parent, ref, q, matrix(d["cols"], spec), pred)
            write(folder / f"{name}-{key}.npz", order=order)
            records.append(
                dict(
                    parent=m,
                    role=name,
                    model=key,
                    moments=tag,
                    inputs=len(cfg["columns"]),
                    active=len(gp.selected_),
                    passes=cfg["passes"],
                    length=gp.length_,
                    fit_s=fit_s,
                    cal_s=cal_s,
                    predict_s=elapsed,
                    rank_s=sort_s,
                    order_sha256=digest_ids(ids[order]),
                    top20_sha256=digest_ids(ids[order[: len(ids) // 5]]),
                )
            )
    return records


def inputs(source, work, report):
    return dict(
        protocol=source.digest,
        tn=sha(source.tn_cfg),
        old_plan=sha(work / "plan.json"),
        scripts={
            k: sha(Path(__file__).with_name(k + ".py"))
            for k in ("iou_cv", "tune_gp", "review_policy", "lock_lists")
        },
        reports={
            k: sha(report / k)
            for k in (
                "shortlist.json",
                "model.json",
                "policy.json",
                "features.csv",
                "gp_search.csv",
                "policies.csv",
            )
        },
        parents={m: source.verify(m)["parent"] for m in FOUR},
    )


def lock(source, work, args):
    out, r = args.out, args.report
    plan = recipes(r, work)
    save_json(r / "recipes.json", plan)
    csv_out(r / "overlap.csv", split_audit(source))
    fixed = fixed_data(source, args.outputs)
    data = inputs(source, work, r)
    records = []
    for m in FOUR:
        records += lock_parent(source, work, m, fixed, plan, out)
        print(m, len(records), "lists", flush=True)
    csv_out(r / "lists.csv", records)
    files = {str(p.relative_to(out)): sha(p) for m in FOUR for p in sorted((out / m).glob("*.npz"))}
    save_json(
        r / "seal.json",
        dict(
            inputs=data,
            recipes=sha(r / "recipes.json"),
            files=files,
            lists=sha(r / "lists.csv"),
            fixed=fixed[3],
        ),
    )


if __name__ == "__main__":
    lock(*cli(__doc__))
