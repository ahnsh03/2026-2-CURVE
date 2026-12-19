"""Keep nearest RGB center, outlier flag and review policy separate.

Use the frozen environment of this study, even after a change of live runtime.
"""
import numpy as np
from archive import PRIMARY, check, read, sha
from quality_estimation.compact_environment import CompactSceneEnvironment, RAW_COLUMNS

FIELDS = ("environment_cluster", "environment_ood", "review_group", "review_threshold")
POLICY = read(PRIMARY / "policy.json")
MAP = np.array(POLICY["group_map"])
CUT = np.array(POLICY["cutoffs"])
OOD = POLICY["ood_group"]


def review_fields(cluster, ood):
    cluster, ood = np.asarray(cluster), np.asarray(ood)
    check(cluster.ndim == 1 and cluster.dtype.kind in "iu"
          and np.all((cluster >= 0) & (cluster < len(MAP))), "nearest RGB cluster")
    check(ood.shape == cluster.shape and ood.dtype.kind == "b", "RGB OOD flag")
    group = np.where(ood, OOD, MAP[cluster])
    return dict(environment_cluster=cluster, environment_ood=ood,
                review_group=group, review_threshold=CUT[group])


def from_rgb(raw):
    env = CompactSceneEnvironment(PRIMARY / "environment").predict(raw)
    return review_fields(env["environment_cluster"], env["environment_ood"])


def checked_fields(data, ids):
    """Reject partial records and never infer cluster IDs from cutoffs."""
    check(all(k in data for k in FIELDS), "incomplete environment fields")
    expected = review_fields(data["environment_cluster"], data["environment_ood"])
    check(expected["review_group"].shape == ids.shape, "environment row count")
    group, cut = data["review_group"], data["review_threshold"]
    check(group.dtype.kind in "iu" and np.array_equal(group, expected["review_group"]),
          "review group inconsistent with RGB cluster/OOD")
    check(cut.dtype.kind == "f" and cut.shape == ids.shape
          and np.allclose(cut, expected["review_threshold"], rtol=0, atol=1e-7),
          "review threshold inconsistent with review group")
    if "group" in data:
        check(np.array_equal(data["group"], group), "conflicting legacy group")
    return expected


def align(source_ids, ids):
    check(source_ids.ndim == ids.ndim == 1 and source_ids.dtype.kind == ids.dtype.kind == "U",
          "string sample IDs")
    index = {value: i for i, value in enumerate(source_ids)}
    check(len(index) == len(source_ids) and len(set(ids)) == len(ids) > 0
          and all(k in index for k in ids), "missing or duplicate environment IDs")
    return np.array([index[k] for k in ids])


def fixed_rgb(path, ids):
    """Read the 12 ordered image statistics, never GT or perception predictions."""
    with np.load(path, allow_pickle=False) as z:
        check(z["columns"].tolist() == list(RAW_COLUMNS), "RGB input order")
        src = z["ids"]
        # The replay archive contains both paths. Require their exact agreement.
        check("env" in z or ("old" in z and "new" in z), "missing RGB statistics")
        raw = z["env"] if "env" in z else z["new"]
        if "old" in z:
            check(np.array_equal(raw, z["old"]), "archived environment paths differ")
        check(raw.shape == (len(src), len(RAW_COLUMNS)) and np.isfinite(raw).all(), path)
        return from_rgb(raw[align(src, ids)])


def fixed_path(outputs):
    return outputs / "gp22_environment_20261220" / "fixed_environment.npz"


def read_fixed(outputs, ids):
    path = fixed_path(outputs)
    check(path.is_file(), "run scripts/run_curve_offline_gp.py restore-environment first")
    with np.load(path, allow_pickle=False) as z:
        check(str(z["environment_sha256"]) == sha(PRIMARY / "environment/compact_state.npz")
              and str(z["policy_sha256"]) == sha(PRIMARY / "policy.json"), path)
        src = z["ids"]
        check(len(src) == len(ids), "fixed environment population")
        order = align(src, ids)
        return {k: v[order] for k, v in checked_fields(z, src).items()}
