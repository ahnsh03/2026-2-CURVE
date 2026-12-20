"""B2 R1 replay. Only RGB and cached RGB statistics are mounted for candidate inputs."""

import time
from pathlib import Path

import numpy as np
import torch
from archive_input import check, read, sha
from build import write_json
from eval_pair import load_net

from quality_estimation.compact_environment import RAW_COLUMNS, CompactSceneEnvironment
from quality_estimation.gp22_features import COLUMNS, GP22Features
from quality_estimation.spatial_features import SpatialProfile
from quality_estimation.spatial_gp import SpatialQualityGP

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "config/b2_models.json"
ID = read(CONFIG)
WORK = Path("/work")
GP = Path("/gp")
LIVE = ROOT / "models/review/gp-cumulative-joint22-20261220/primary"
OLD = ROOT / "models/review/gp-cumulative-joint28-20261208/primary"
POLICY = read(LIVE / "policy.json")
STATIC = list(
    dict.fromkeys(
        read(OLD / "bundle_manifest.json")["ordered_features"][:10] + list(RAW_COLUMNS)
    )
)
SOURCE = {
    "R1": "d006180b893e06f85d9c9cee4dca41d2bc4c3d0e363507fdbf3aa1f0e878a879",
    "GP_cal": "c6f3a24f847115fff41e3668f040d80d763c30f4fd6cec368368c9b82b03004b",
}


def load_gp():
    for key, name in (
        ("gp", "joint_gp.npz"),
        ("calibration", "calibration.json"),
        ("cal_rows", "GP_cal.npz"),
    ):
        check(sha(GP / name) == ID[key + "_sha256"], key)
    gp = SpatialQualityGP.load(GP / "joint_gp.npz")
    check(
        str(gp.checkpoint_sha256_) == ID["checkpoint_sha256"]
        and gp.feature_names_.tolist() == list(COLUMNS)
        and gp.target_names_.tolist()
        == ["lane_iou_30m", "near_error", "far_error", "upper_hood_fp"],
        "B2 GP",
    )
    return gp


def environment(role):
    directory = Path("/input") / role
    check(not list(directory.glob("*.y.npy")), "candidate GT must not be mounted")
    rows = []
    ids = []
    for stem in sorted(directory.glob("*.json")):
        info = read(stem)
        check(info["source"] == SOURCE[role] and len(ids) == int(stem.stem), role)
        s = np.load(stem.with_suffix(".s.npy"))
        check(s.shape == (len(info["ids"]), len(STATIC)), "static inputs")
        ids += info["ids"]
        rows.append(s[:, [STATIC.index(col) for col in RAW_COLUMNS]])
    check(len(set(ids)) == len(ids) == (15000 if role == "R1" else 3815), "IDs")
    return np.asarray(ids), np.vstack(rows)


def groups(raw):
    d = CompactSceneEnvironment(LIVE / "environment").predict(raw)
    g = np.where(
        d["environment_ood"],
        POLICY["ood_group"],
        np.array(POLICY["group_map"])[d["environment_cluster"]],
    )
    return dict(
        cluster=d["environment_cluster"],
        ood=d["environment_ood"],
        group=g,
        cut=np.array(POLICY["cutoffs"])[g],
    )


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    net, digest = load_net(ID["recorded_id"])
    check(
        digest == ID["checkpoint_sha256"]
        and sha(Path("/runout/protocol.json")) == ID["protocol_sha256"],
        "B2",
    )
    gp = load_gp()
    profile = SpatialProfile.load()
    check(profile.regions_sha256 == str(gp.regions_sha256_), "ROI")
    extract = GP22Features(profile, "cuda", marking_classes=ID["marking_classes"])
    ids, env = environment("R1")
    dst = WORK / "blocks"
    dst.mkdir(exist_ok=True)
    features = []
    code = sha(Path(__file__))
    start = time.monotonic()
    files = {}
    for off in range(0, len(ids), 128):
        path = dst / f"{off:05}.npz"
        batch = ids[off : off + 128]
        if not path.exists():
            images = np.load(Path("/input/R1") / f"{off:05}.x.npy")
            check(
                images.shape == (len(batch), 384, 640, 3) and images.dtype == np.uint8,
                "RGB",
            )
            x, pred = [], []
            for b in torch.from_numpy(images).split(8):
                rgb = b.cuda().permute(0, 3, 1, 2).float().mul_(1 / 255)
                drive, mark = net(rgb)
                x.append(extract(rgb, drive, mark))
                cls = mark.argmax(1)[:, 12:372]
                pred.append(
                    np.packbits(((cls == 1) | (cls == 2)).cpu().numpy(), axis=-1)
                )
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                ids=batch,
                x=np.vstack(x),
                pred=np.vstack(pred),
                checkpoint=digest,
                code=code,
            )
            tmp.replace(path)
        with np.load(path) as d:
            check(
                str(d["code"]) == code
                and str(d["checkpoint"]) == digest
                and np.array_equal(d["ids"], batch),
                "block identity",
            )
            features.append(d["x"])
        files[path.name] = sha(path)
        if off % 1024 == 0:
            print(off + len(batch), round(time.monotonic() - start, 2), flush=True)
    x = np.vstack(features)
    check(x.shape == (15000, 22) and np.isfinite(x).all(), "X")
    m, cov = gp.predict(x, observation=False)
    check(np.isfinite(m).all() and np.isfinite(cov).all(), "GP output")
    np.savez_compressed(
        WORK / "predictions.npz", ids=ids, x=x, mean=m, cov=cov, **groups(env)
    )
    write_json(
        WORK / "inference.json",
        dict(
            identity=ID,
            code=code,
            columns=list(COLUMNS),
            source=SOURCE["R1"],
            files=files,
            output=sha(WORK / "predictions.npz"),
            seconds=time.monotonic() - start,
        ),
    )
    print("B2 R1 complete", len(ids))


if __name__ == "__main__":
    run()
