"""Archive identity, calibration reserve targets, and blind design matrix assembly."""

import argparse
import csv
import itertools
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from archive import PARENTS, PRIMARY, check, read, sha
from sources import EVAL, setup
from study import targets, verify_model

from quality_estimation.compact_environment import CompactSceneEnvironment
from quality_estimation.spatial_features import SpatialProfile
from quality_estimation.tolerant_review import tolerant_statistics


def csv_out(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f"{v:.12g}" if isinstance(v, (float, np.floating)) else v for k, v in row.items()}
            )


def save_json(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def split_audit(source):
    manifests = {r: source.rows(r) for r in ["GP_fit", "GP_cal", *EVAL.values()]}
    report = []
    for a, b in itertools.combinations(manifests, 2):
        record = dict(first=a, second=b)
        for key in ("id", "pixel", "session", "road"):
            common = {r[key] for r in manifests[a]} & {r[key] for r in manifests[b]}
            record["common_" + key] = len(common)
            if key in ("id", "pixel") or a.startswith("GP_"):
                check(not common, (a, b, key))
        report.append(record)
    return report


def raw_features(source, work, m, role, geometry=False):
    folder = work / "features" / f"{m}-{role}"
    receipt = read(folder / "complete.json")
    digest = source.verify(m)["parent"]
    check(receipt["model"] == digest and receipt["n"] == source.count(m, role), folder)
    keys = ["x", "env", "nf", "new", "ids"]
    if role == "GP_cal":
        keys.append("pred")
    values = {k: [] for k in keys}
    names = None
    for off in range(0, receipt["n"], 128):
        path = folder / f"{off:05}.npz"
        check(sha(path) == receipt["files"][path.name], path)
        with np.load(path) as z:
            check(str(z["parent"]) == digest, path)
            if names is None:
                names = z["names"].tolist()
            check(names == z["names"].tolist(), path)
            for key in keys:
                values[key].append(z[key])
    data = {k: np.concatenate(x) for k, x in values.items()}
    if geometry:
        from geometry import load_geometry

        data["geom"] = load_geometry(work, m, role)
    rows = source.rows(role)[: receipt["n"]]
    np.testing.assert_array_equal(data["ids"], [r["id"] for r in rows])
    np.testing.assert_array_equal(data["nf"][:, 0] - data["nf"][:, 1], data["x"][:, 27])
    for key in ("weather", "session", "road", "hour"):
        data[key] = np.array([r[key] for r in rows])
    hours = data["hour"].astype(int)
    data["period"] = np.select(
        [(hours >= 8) & (hours <= 15), (hours <= 4) | (hours >= 19)],
        ["day", "night"],
        default="transition",
    )
    env = CompactSceneEnvironment(PRIMARY / "environment").predict(data["env"])
    data["cluster"] = np.where(env["environment_ood"], 5, env["environment_cluster"])
    data["group"] = np.array([0, 0, 1, 2, 2, 3])[data["cluster"]]
    return data, names


def measure_frame(pair, regions):
    """Recreate cycle.one_stats for the unused GP_cal tail only, plus integrity probes."""
    frame, packed = pair
    frame = frame[12:372]
    valid = (frame & 4) > 0
    gt = np.isin(frame & 3, [1, 2]) & valid
    pred = np.unpackbits(packed, axis=-1).astype(bool) & valid
    visible = (frame & 32) > 0
    raw = tolerant_statistics(pred, gt, regions, 1)
    dilated = cv2.dilate(pred.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    adjusted = raw.copy()
    adjusted[:, 0] = np.bincount(regions[visible], minlength=9)
    adjusted[:, 1] = np.bincount(regions[visible & dilated], minlength=9)
    tp = np.count_nonzero(pred & gt)
    return raw, adjusted, np.array([tp, pred.sum() - tp, gt.sum() - tp], np.int32)


def prepare_reserve(source, work, m):
    check(m in PARENTS, m)
    data, _ = raw_features(source, work, m, "GP_cal")
    digest = source.verify(m)["parent"]
    folder = source.bank / "cache/GP_cal"
    check(read(folder / "complete.json")["protocol"] == source.digest, folder)
    regs = SpatialProfile.load().native[::2, ::2]
    original = source.shards(m, "GP_cal", 2048, digest, truth=True)
    keys = ("raw", "visible", "counts")
    with ThreadPoolExecutor(4) as pool:
        for off in [0, *range(2048, len(data["ids"]), 128)]:
            path = folder / f"{off:05}.json"
            receipt = read(path)
            check(
                receipt["protocol"] == source.digest
                and receipt["range_m"] == 30
                and receipt["ids"] == data["ids"][off : off + 128].tolist(),
                path,
            )
            frames = np.load(folder / f"{off:05}.y.npy")
            pairs = zip(frames, data["pred"][off : off + 128])
            batch = pool.map(lambda pair: measure_frame(pair, regs), pairs)
            for key, val in zip(keys, zip(*batch)):
                value = np.stack(val)
                if off == 0:
                    np.testing.assert_array_equal(value, original[key][: len(value)])
                else:
                    original[key] = np.concatenate((original[key], value))
    y, valid, flags = targets(original)
    check(len(y) == len(data["ids"]), m)
    path = work / f"reserve-{m}.npz"
    with path.open("xb") as stream:
        np.savez(stream, ids=data["ids"], parent=digest, y=y, valid=valid, critical=flags["critical"])
    print(m, "GP_cal verified", len(y), "frames", flush=True)


def archived_labels(source, m, role, n):
    digest = source.verify(m)["parent"]
    folder = (source.extra if role == "TN" else source.root(m)) / "truth" / m / role
    acc = {k: [] for k in ("raw", "visible", "counts")}
    for off in range(0, n, 128):
        path = folder / f"{off:05}.npz"
        with np.load(path) as z:
            check(str(z["parent"]) == digest, path)
            for key in acc:
                value = z[key]
                check(len(value) == min(128, n - off), path)
                acc[key].append(value)
    return targets({k: np.concatenate(v) for k, v in acc.items()})


def subset(d, idx):
    return {k: v[idx] for k, v in d.items()}


def training(source, work, m, *, reserve=False, geometry=False):
    """Only fit/calibration rows. No R1/R2/R3/TN GT or candidate data in development."""
    rec = source.verify(m)
    if m == "GP3":
        from quality_estimation.spatial_gp import SpatialQualityGP

        gp = SpatialQualityGP.load(source.pool / "selectors/GP3/gp.npz")
        check(
            str(gp.checkpoint_sha256_) == rec["parent"]
            and gp.kernel_mode == "isotropic"
            and gp.feature_groups is None
            and gp.length_multiplier == 4
            and gp.noise_variance == 0.02
            and gp.task_correlation == 0.5
            and gp.feature_names_.tolist() == rec["features"],
            m,
        )
    else:
        gp = verify_model(source, m, rec)
    member = read(source.root(m) / "selectors" / m / "membership.json")
    parts = {}
    for role, key in [("GP_fit", "fit"), ("GP_cal", "cal")]:
        data, names = raw_features(source, work, m, role, geometry=geometry)
        data.pop("pred", None)
        n = member[role]["pool_read"]
        if key == "cal" and reserve:
            with np.load(work / f"reserve-{m}.npz") as z:
                check(str(z["parent"]) == rec["parent"], m)
                np.testing.assert_array_equal(z["ids"], data["ids"])
                y, valid, critical = z["y"], z["valid"], z["critical"]
        else:
            y, valid, flags = archived_labels(source, m, role, n)
            data = subset(data, slice(0, n))
            critical = flags["critical"]
        lookup = {sid: i for i, sid in enumerate(data["ids"][:n])}
        idx = np.array([lookup[x] for x in member[role]["ids"]])
        check(len(set(idx)) == len(idx) == rec[key] and valid[idx].all(), role)
        data.update(y=y, critical=critical)
        parts[key] = subset(data, idx)
        if key == "cal" and reserve:
            # Exclude all three models' calibration members, including replacements.
            used = set().union(
                *(
                    set(read(source.root(j) / "selectors" / j / "membership.json")[role]["ids"])
                    for j in PARENTS
                )
            )
            take = ~np.isin(data["ids"], list(used)) & (np.arange(len(y)) >= 1000)
            parts["dev"] = subset(data, take)
        if key == "fit":
            first = names
        check(names == first, role)
    x = parts["fit"]["x"]
    np.testing.assert_allclose(gp.X_, (x - gp.x_mean_) / gp.x_scale_, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(gp.y_mean_, parts["fit"]["y"].mean(0), atol=1e-11)
    check(not (set(parts["fit"]["session"]) & set(parts["cal"]["session"])), m)
    return gp, names, parts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", choices=PARENTS)
    source, work, args = setup(parser)
    cv2.setNumThreads(1)
    prepare_reserve(source, work, args.parent)
