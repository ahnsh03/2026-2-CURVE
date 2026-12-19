"""Frozen splits, 30 m targets, and experimental GP inputs. No deployment loader."""

from time import perf_counter

import numpy as np

from archive import PARENTS, PRIMARY, check, read, sha
from quality_estimation.compact_environment import CompactSceneEnvironment
from quality_estimation.review_targets import IMAGE_BANDS
from quality_estimation.spatial_gp import SpatialQualityGP

REFERENCE = {
    "G1-1": "28_all",
    "G1-0": "27_no_disagreement",
    "G2-1": "26_no_fractions",
    "G2-0": "25_no_drivable",
}
PAIRS = ("G1-2", "G1-3", "G2-2", "G2-3")
VARIANTS = sorted([*REFERENCE, *PAIRS])
POLICIES = ("auto", "fixed")
BUDGET = 3000
W = np.array([1.0, 0.25, 0.5])
CUT = np.array([0.5, 0.7, 0.7, 0.6])
TARGETS = ["lane_iou_30m", "near_error", "far_error", "upper_hood_fp"]
CASE_NAMES = ("LL_small", "HH_small", "HL", "LH")


def targets(pack):
    """Equivalent to the archived select_arms.truth and four_group_support.labels."""
    counts, visible, raw = (pack[k] for k in ("counts", "visible", "raw"))
    union = counts.sum(1)
    iou = np.divide(counts[:, 0], union, out=np.full(len(union), np.nan), where=union > 0)
    valid = np.isfinite(iou)
    flags = {}
    for band in ("near", "far"):
        idx = IMAGE_BANDS[band]
        g, h, p, matched = visible[:, idx].sum(1).T
        flags[band + "_fn"] = (g >= 200) & (h < 0.8 * g)
        flags[band + "_fp"] = (p >= 50) & (matched < 0.8 * p)
        valid &= (raw[:, idx, 0].sum(1) < 50) | (g >= 200) | flags[band + "_fp"]
    _, _, p, matched = raw[:, IMAGE_BANDS["offroad"]].sum(1).T
    flags["off_fp"] = (p >= 100) & (matched < 0.8 * p)
    valid &= ~((p >= 50) & (p < 100) & (matched < 0.8 * p))
    near = flags["near_fn"] | flags["near_fp"]
    flags["critical"] = near | flags["off_fp"]
    flags["far_error"] = flags["far_fn"] | flags["far_fp"]
    y = np.column_stack((iou, near, flags["far_error"], flags["off_fp"]))
    return y, valid, flags


def factors(nf):
    n, f = nf.T
    return np.column_stack((n, f, (n + f) * np.float32(0.5), n - f))


def thresholds(fit):
    n, f, _, d = fit.T
    return dict(
        n25=np.quantile(n, 0.25),
        n75=np.quantile(n, 0.75),
        f25=np.quantile(f, 0.25),
        f75=np.quantile(f, 0.75),
        abs_d50=np.median(abs(d)),
    )


def cases(values, limits):
    n, f, _, d = values.T
    small = abs(d) <= limits["abs_d50"]
    nl, nh = n <= limits["n25"], n > limits["n75"]
    fl, fh = f <= limits["f25"], f > limits["f75"]
    check(limits["n25"] <= limits["n75"] and limits["f25"] <= limits["f75"], limits)
    return np.select([nl & fl & small, nh & fh & small, nh & fl, nl & fh], CASE_NAMES, default="other")


def design(x, variant, values=None):
    check(x.shape[1] == 28 and variant in VARIANTS, variant)
    base = x[:, :27] if variant.startswith("G1") else np.delete(x, [10, 15, 27], axis=1)
    mode = int(variant[-1])
    if mode == 0:
        return base
    if mode == 1:
        return np.column_stack((base, x[:, 27]))
    return np.column_stack((base, values[:, :2] if mode == 2 else values[:, 2:]))


def fit(original, x, y, policy, cls=SpatialQualityGP):
    active = np.count_nonzero(x.astype(np.float64).var(0))
    mult = original.length_multiplier if policy == "auto" else original.length_ / np.sqrt(active)
    return cls(
        length_multiplier=mult,
        noise_variance=original.noise_variance,
        task_correlation=original.task_correlation,
        kernel_mode=original.kernel_mode,
        feature_groups=original.feature_groups,
        kernel_group_weights=original.kernel_group_weights,
    ).fit(x, y)


def choose(ids, mu, errors, reference, group, budget=BUDGET):
    utility = errors @ W
    score = (
        np.searchsorted(reference, utility, "left") + np.searchsorted(reference, utility, "right")
    ) / (2 * len(reference))
    margin = mu - CUT[group]
    yes, no = np.flatnonzero(margin < 0), np.flatnonzero(margin >= 0)
    order = np.r_[yes[np.lexsort((ids[yes], -score[yes]))], no[np.lexsort((ids[no], margin[no]))]]
    return order[:budget], score, len(yes)


def verify_model(archive, parent, receipt):
    root = archive.bank / "selectors" / parent
    gp = SpatialQualityGP.load(root / "gp.npz")
    manifest = read(PRIMARY / "bundle_manifest.json")
    policy = read(PRIMARY / "policy.json")
    check(gp.feature_names_.tolist() == receipt["features"] == manifest["ordered_features"], root)
    check([i for i, c in enumerate(gp.feature_names_) if "drivable" in c] == [10, 15, 27], root)
    check(gp.target_names_.tolist() == TARGETS and str(gp.checkpoint_sha256_) == receipt["parent"], root)
    check(
        gp.kernel_mode == "isotropic"
        and gp.feature_groups is None
        and gp.kernel_group_weights is None
        and gp.length_multiplier == 4
        and gp.noise_variance == 0.02
        and gp.task_correlation == 0.5
        and gp.length_ == 4 * np.sqrt(28),
        root,
    )
    np.testing.assert_array_equal(gp.selected_, np.arange(28))
    np.testing.assert_array_equal(gp.x_weight_, np.ones(28))
    p = archive.protocol
    check(
        p["cutoffs"] == policy["cutoffs"] == CUT.tolist()
        and p["error_weights"] == policy["utility_weights"] == W.tolist()
        and p["admissions"] == BUDGET
        and p["pool_size"] == 15000
        and p["score_range_m"] == 30
        and p["visible_fn_min_px"] == 200
        and p["fp_min_px"] == [50, 50, 100],
        parent,
    )
    return gp


def inputs(archive, parent, maps=None):
    """Read GT only for fit/cal. Roles are bound to archived IDs, even for replacements."""
    rec = archive.verify(parent)
    root = archive.bank / "selectors" / parent
    model = verify_model(archive, parent, rec)
    membership = read(root / "membership.json")
    env = CompactSceneEnvironment(PRIMARY / "environment")
    result = {}
    for role, n in archive.roles(parent):
        rows = archive.rows(role)[:n]
        ids = np.array([r["id"] for r in rows])
        for off in range(0, n, 128):
            path = archive.old / "cache" / role / f"{off:05}.json"
            receipt = read(path)
            check(
                receipt["source"] == archive.protocol["roles"][role]["sha256"]
                and receipt["ids"][: n - off] == ids[off : off + 128].tolist(),
                path,
            )
        original = archive.shards(parent, role, n, rec["parent"])
        idx = np.arange(n)
        if role in ("GP_fit", "GP_cal"):
            lookup = {sid: i for i, sid in enumerate(ids)}
            idx = np.array([lookup[sid] for sid in membership[role]["ids"]])
            check(len(set(idx)) == len(idx) == (1400 if role == "GP_fit" else 1000), role)
        split = "eval" if role.startswith("R") else role[3:]
        e = env.predict(original["env"][idx])
        cluster = np.where(e["environment_ood"], 5, e["environment_cluster"])
        data = dict(
            ids=ids[idx],
            x=original["x"][idx],
            cluster=cluster,
            group=np.array([0, 0, 1, 2, 2, 3])[cluster],
        )
        for key in ("session", "weather", "hour"):
            data[key] = np.array([r[key] for r in rows])[idx]
        if maps is not None:
            path = maps / f"{parent}-{role}.npz"
            with np.load(path) as z:
                check(
                    str(z["source"]) == archive.protocol["roles"][role]["sha256"]
                    and str(z["parent"]) == rec["parent"]
                    and z["nf"].dtype == np.float32
                    and z["nf"].shape == (n, 2),
                    path,
                )
                v = factors(z["nf"])
                np.testing.assert_array_equal(v[:, 3], original["x"][:, 27])
                data["values"] = v[idx]
                data["timing"] = {
                    k: z[k].item() for k in ("forward_s", "summary_s", "wall_s", "tf32", "deterministic")
                }
                data["timing"].update(pool_read=n, used=len(idx), max_abs_d_error=0.0, sha256=sha(path))
        if split != "eval":
            package = archive.shards(parent, role, n, rec["parent"], truth=True)
            y, valid, flags = targets(package)
            check(valid[idx].all(), role)
            data.update(y=y[idx], flags={k: val[idx] for k, val in flags.items()})
        result[split] = data
    tx = result["fit"]["x"]
    np.testing.assert_allclose(model.X_, (tx - model.x_mean_) / model.x_scale_, atol=1e-11, rtol=1e-10)
    np.testing.assert_allclose(model.y_mean_, result["fit"]["y"].mean(0), atol=1e-11)
    check(len(set().union(*(set(v["ids"]) for v in result.values()))) == 17400, parent)
    return model, result


def original_selection(archive, parent, data):
    k = PARENTS.index(parent) + 1
    path = archive.bank / "selection" / f"GP{k}.json"
    scores = path.with_name(f"GP{k}-scores.npz")
    s = read(path)
    check(
        sha(path) == path.with_suffix(".sha256").read_text().strip()
        and sha(scores) == s["score_sha256"]
        and s["protocol"] == archive.digest,
        path,
    )
    baseline = np.array(s["indices"])
    np.testing.assert_array_equal(data["ids"][baseline], s["ids"])
    with np.load(scores) as z:
        check(str(z["parent"]) == s["parent_sha256"] == archive.verify(parent)["parent"], scores)
        np.testing.assert_array_equal(z["ids"], data["ids"])
        np.testing.assert_array_equal(z["group"], data["group"])
        return baseline, z["quality"], z["spatial"], z["percentile"]


def score(model, data, variant, policy):
    t = perf_counter()
    tx, cx, x = [
        design(d["x"], variant, d.get("values")) for d in (data["fit"], data["cal"], data["eval"])
    ]
    prepared = perf_counter()
    gp = fit(model, tx, data["fit"]["y"], policy)
    fitted = perf_counter()
    cal, cov = gp.predict(cx, observation=False)
    reference = np.sort(cal[:, 1:] @ W)
    sd = np.sqrt(np.maximum(cov[:, 0, 0] + gp.noise_variance * gp.y_scale_[0] ** 2, 1e-9))
    interval = np.quantile((data["cal"]["y"][:, 0] - cal[:, 0].clip(0, 1)) / sd, [0.05, 0.95])
    ready = perf_counter()
    pred = gp.predict_mean(x)
    inferred = perf_counter()
    mu = pred[:, 0].clip(0, 1)
    ids = data["eval"]["ids"]
    selected, rank, eligible = choose(ids, mu, pred[:, 1:], reference, data["eval"]["group"])
    check(len(np.unique(selected)) == BUDGET and np.isfinite(pred).all(), variant)
    return dict(
        ids=ids[selected],
        selected=selected,
        mu=mu,
        errors=pred[:, 1:],
        rank=rank,
        eligible=eligible,
        reference=reference,
        interval=interval,
        features=x.shape[1],
        active=len(gp.selected_),
        length=gp.length_,
        multiplier=gp.length_multiplier,
        prepare_s=prepared - t,
        fit_s=fitted - prepared,
        calibration_s=ready - fitted,
        inference_s=inferred - ready,
    )
