"""Re-fit GP22 on the new 5-class perception outputs. No policy tuning or deployment."""

import csv
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from archive_input import LOCK, check, read, sha
from build import write_json
from dataset import measure_frame
from eval_pair import load_net, save_rows
from inputs import audited_shards, rgb_block
from masks import grid_from_bytes
from pair_metrics import part
from paired_inputs import DATA_ID, LABELS, LOCKED, RGB
from scipy.stats import rankdata, spearmanr
from study import TARGETS, targets
from train_control import NAME, OUT

from quality_estimation.gp22_features import COLUMNS, GP22Features
from quality_estimation.spatial_features import SpatialProfile
from quality_estimation.spatial_gp import SpatialQualityGP

DEST = OUT / "gp22"
CFG = Path(__file__).resolve().parents[3] / "config/curve_offline_gp.json"
RESERVE = Path("/reserve")
SIZES = {"GP_fit": 1912, "GP_cal": 1000, "fixed_test": 2160}


def membership():
    check((LABELS / "_SUCCESS").read_text().strip() == DATA_ID, "v2")
    protocol = read(LABELS / "protocol.json")
    check(protocol["lock"] == LOCK and protocol["radius_m"] == 30, "archive identity")
    shards = audited_shards(LABELS, DATA_ID)
    result = {}
    used = {k: set() for k in ("session", "id", "rgb_sha", "pixel")}
    for role, size in SIZES.items():
        f = LOCKED / (role + ".jsonl")
        check(sha(f) == protocol["inputs"][role], "role")
        all_rows = list(map(json.loads, f.open()))
        for key, s in used.items():
            info = {r[key] for r in all_rows}
            check(info.isdisjoint(s), key)
            s.update(info)
        rows = []
        for z in sorted((LABELS / role).glob("*.zip")):
            check(sha(z) == shards[role + "/" + z.name], "mask")
            with zipfile.ZipFile(z) as stream:
                for line in stream.read("frames.jsonl").splitlines():
                    r = json.loads(line)
                    row = all_rows[r["index"]]
                    check(
                        all(row[k] == r[k] for k in used) and r["view"] == "front",
                        "input identity",
                    )
                    check(int(z.stem) + int(r["member"]) == len(rows), "sequence")
                    rows.append(dict(row, pos=len(rows), index=r["index"]))
        check(len({r["id"] for r in rows}) == size == len(rows), role)
        result[role] = rows
        if role == "GP_fit":
            taken = {r["id"] for r in rows}
            result["reserve"] = [
                dict(r, pos=None, index=i)
                for i, r in enumerate(all_rows)
                if r["id"] not in taken
            ]
    return result


def input_row(row):
    role = row["role"]
    off, j = divmod(row["index"], 128)
    ids, x = rgb_block(RGB / role / f"{128 * off:05}")
    check(ids[j] == row["id"], "RGB order")
    if row["pos"] is None:
        # Only needed when the new model makes a previously unambiguous target ambiguous.
        check(role == "GP_fit", "fit-only replacements")
        src = RESERVE / f"{128 * off:05}"
        info = read(src.with_suffix(".json"))
        check(
            info["protocol"] == LOCK
            and info["ids"] == ids
            and info["range_m"] == 30
            and info["source"] == read(LABELS / "protocol.json")["inputs"]["GP_fit"],
            "reserve",
        )
        packed = np.load(src.with_suffix(".y.npy"), mmap_mode="r")[j].copy()
    else:
        block, k = divmod(row["pos"], 128)
        with zipfile.ZipFile(LABELS / role / f"{128 * block:05}.zip") as z:
            g = grid_from_bytes(z.read(f"{k:03}.grid.z"))
        # Only lane eval bits and the independent visibility mask are needed by measure_frame.
        packed = np.where(g[0] == 4, 0, g[0]) | (g[2] << 2) | (g[5] << 5)
    return x[j], packed


@torch.inference_mode()
def features(net, extract, roi, rows):
    xs, stats = [], []
    with ThreadPoolExecutor(4) as pool:
        for off in range(0, len(rows), 8):
            images, labels = zip(*(input_row(r) for r in rows[off : off + 8]))
            rgb = (
                torch.from_numpy(np.stack(images))
                .cuda()
                .permute(0, 3, 1, 2)
                .float()
                .mul_(1 / 255)
            )
            drive, mark = net(rgb)
            xs.append(extract(rgb, drive, mark))
            cls = mark.argmax(1)[:, 12:372]
            pred = np.packbits(((cls == 1) | (cls == 2)).cpu().numpy(), axis=-1)
            stats.extend(
                pool.map(
                    lambda pair: measure_frame(pair, roi),
                    zip(labels, pred, strict=True),
                )
            )
    pack = {
        k: np.stack(v)
        for k, v in zip(("raw", "visible", "counts"), zip(*stats), strict=True)
    }
    y, valid, _ = targets(pack)
    x = np.concatenate(xs)
    check(x.shape == (len(rows), 22) and np.isfinite(x).all(), "features")
    return {
        "x": x,
        "y": y,
        "eligible": valid,
        "ids": np.asarray([r["id"] for r in rows]),
        "counts": pack["counts"],
    }


def fill_fit(batch, reserve, compute):
    keep = batch["eligible"]
    skipped = batch["ids"][~keep]
    if not len(skipped):
        return batch, skipped
    chunks = [{k: v[keep] for k, v in batch.items()}]
    missing = len(skipped)
    for off in range(0, len(reserve), 128):
        extra = compute(reserve[off : off + 128])
        take = np.flatnonzero(extra["eligible"])[:missing]
        chunks.append({k: v[take] for k, v in extra.items()})
        missing -= len(take)
        if not missing:
            break
    check(missing == 0, "unfilled fit")
    return {k: np.concatenate([d[k] for d in chunks]) for k in batch}, skipped


def moments(gp, x):
    m, cov = gp.predict(x, observation=False)
    sd = np.sqrt(np.maximum(cov[:, 0, 0], 0) + gp.noise_variance * gp.y_scale_[0] ** 2)
    check(
        np.isfinite(m).all() and np.isfinite(sd).all() and (sd > 0).all(), "predictions"
    )
    return m, sd


def regression(y, mu, lo, hi):
    ok = np.isfinite(y)
    e = mu[ok] - y[ok]
    rho = (
        float(spearmanr(mu[ok], y[ok]).statistic)
        if np.ptp(mu[ok]) and np.ptp(y[ok])
        else None
    )
    return {
        "n": int(ok.sum()),
        "mae": float(abs(e).mean()),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "bias": float(e.mean()),
        "spearman": rho,
        "coverage90": float(((lo[ok] <= y[ok]) & (y[ok] <= hi[ok])).mean()),
        "width90": float((hi[ok] - lo[ok]).mean()),
    }


def spatial(data, m):
    ok = data["eligible"]
    result = {}
    for k, key in enumerate(TARGETS[1:], 1):
        pos = data["y"][ok, k] == 1
        score = m[ok, k]
        n = int(pos.sum())
        auc = (
            (rankdata(score)[pos].sum() - n * (n + 1) / 2) / (n * (len(pos) - n))
            if 0 < n < len(pos)
            else None
        )
        result[key] = {
            "eligible": len(pos),
            "positive": n,
            "auc": float(auc) if auc is not None else None,
            "brier": float(np.mean((np.clip(score, 0, 1) - pos) ** 2)),
        }
    return result


def check_counts(data):
    folder = OUT / "scores" / NAME / "fixed_test"
    with (folder / "frames.csv").open() as stream:
        counts = list(csv.DictReader(stream))
    check(data["ids"].tolist() == [r["id"] for r in counts], "test IDs")
    np.testing.assert_array_equal(
        data["counts"],
        [[int(r["lane_" + k]) for k in ("tp", "fp", "fn")] for r in counts],
    )


def main():
    torch.set_num_threads(2)
    cfg = read(CFG)
    check(list(COLUMNS) == cfg["columns"], "column order")
    net, digest = load_net(NAME)
    profile = SpatialProfile.load()
    extract = GP22Features(profile, "cuda", marking_classes=5)

    def compute(rows):
        return features(net, extract, profile.native[::2, ::2], rows)

    roles = membership()
    DEST.mkdir(exist_ok=True)
    code = sha(Path(__file__))

    def store(role, d, **kw):
        np.savez_compressed(
            DEST / (role + ".npz"),
            checkpoint=digest,
            mask=DATA_ID,
            columns=COLUMNS,
            targets=TARGETS,
            code=code,
            **d,
            **kw,
        )

    fit, skipped = fill_fit(compute(roles["GP_fit"]), roles["reserve"], compute)
    check(len(set(fit["ids"])) == 1912 and fit["eligible"].all(), "fit membership")
    store("GP_fit", fit, skipped=skipped)
    print("GP fit", len(fit["ids"]), "replaced", len(skipped), flush=True)
    gp = SpatialQualityGP(**cfg["gp"]).fit(fit["x"], fit["y"])
    gp.feature_names_ = np.asarray(COLUMNS)
    gp.target_names_ = np.asarray(TARGETS)
    gp.checkpoint_sha256_ = digest
    gp.regions_sha256_ = read(CFG.parent / "roi9_front_v1/profile.json")[
        "regions_sha256"
    ]
    path = DEST / "joint_gp.npz"
    if not path.exists():
        gp.save(path)
    reload = SpatialQualityGP.load(path)
    check(
        str(reload.checkpoint_sha256_) == digest
        and reload.feature_names_.tolist() == list(COLUMNS),
        "GP identity",
    )
    cal = compute(roles["GP_cal"])
    m, sd = moments(gp, cal["x"])
    loaded, other = moments(reload, cal["x"])
    np.testing.assert_allclose(m, loaded, atol=1e-9, rtol=0)
    np.testing.assert_allclose(sd, other, atol=1e-9, rtol=0)
    y = cal["y"][:, 0]
    resid = (y - m[:, 0].clip(0, 1)) / sd
    q = np.quantile(resid[np.isfinite(resid)], [0.05, 0.95])
    store("GP_cal", cal, mean=m, sd=sd)
    valid = int(np.isfinite(resid).sum())
    calibration = {
        "model": NAME,
        "checkpoint": digest,
        "gp_sha256": sha(path),
        "columns": list(COLUMNS),
        "interval": q.tolist(),
        "cal_valid_iou": valid,
        "method": "5th and 95th percentiles of signed IoU residual / predictive SD, bounds clipped to [0,1]",
    }
    write_json(DEST / "calibration.json", calibration)
    print("Calibrated", valid, q, flush=True)
    test = compute(roles["fixed_test"])
    check_counts(test)
    m, sd = moments(reload, test["x"])
    mu = m[:, 0].clip(0, 1)
    lo, hi = (mu + sd * q[0]).clip(0, 1), (mu + sd * q[1]).clip(0, 1)
    store("fixed_test", test, mean=m, sd=sd, lower=lo, upper=hi)
    weather = np.array([r["weather"] for r in roles["fixed_test"]])
    period = np.array([part(int(r["hour"])) for r in roles["fixed_test"]])
    group = np.array([w + "_" + p for w, p in zip(weather, period)])

    def metric(ix):
        return regression(test["y"][ix, 0], mu[ix], lo[ix], hi[ix])

    by_env = {key: metric(group == key) for key in sorted(set(group.tolist()))}
    check(len(by_env) == 18, "environment coverage")
    report = dict(
        **calibration,
        fit=len(fit["ids"]),
        replaced=len(skipped),
        active=len(gp.selected_),
        target_names=TARGETS,
        split={
            k: {
                "n": len(d["ids"]),
                "eligible": int(d["eligible"].sum()),
                "positives": d["y"][d["eligible"], 1:].sum(0).astype(int).tolist(),
            }
            for k, d in [("fit", fit), ("cal", cal), ("test", test)]
        },
        fixed=metric(slice(None)),
        spatial=spatial(test, m),
        environment=by_env,
        daypart={key: metric(period == key) for key in ("day", "transition", "night")},
        mean18_mae=float(np.mean([d["mae"] for d in by_env.values()])),
        params=cfg["gp"],
        code=code,
        gp_features=sha(CFG.parent.parent / "src/quality_estimation/gp22_features.py"),
        mask=DATA_ID,
        inputs={role: sha(DEST / (role + ".npz")) for role in SIZES},
    )
    write_json(DEST / "summary.json", report)
    save_rows(
        DEST / "environments.csv", [dict(environment=k, **v) for k, v in by_env.items()]
    )
    print("GP22 fixed", report["fixed"], report["spatial"], flush=True)


if __name__ == "__main__":
    main()
