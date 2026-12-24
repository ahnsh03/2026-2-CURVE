"""Refit B0 on the frozen 30 m study membership, calibrate the streaming gate separately."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from archive import read, sha
from dataset import archived_labels, training
from enrich import fit, pool
from environment_fields import from_rgb
from pool22 import COLS, x22
from sources import Source
from b0_review import B0, B0Review, NAMES

ORIGINAL = Path("models/review/gp-cumulative-joint22-20261220")


def dump(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False, default=lambda x: x.tolist())
        + "\n"
    )


def prepare(runs, outputs, destination):
    root = outputs / "gp22_20261219"
    source = Source(runs, outputs)
    data = pool(source, root, "B0")
    _, names, parts = training(source, outputs / "quality_inputs_20261219", "B0")
    cal = parts["cal"]
    cx = x22(cal, names)
    ids = np.load(root / "B0/members-selected.npz")["ids"]
    index = {
        sid: i for i, sid in enumerate(data["ids"]) if data["kind"][i] == "reserve"
    }
    ix = np.array([index[sid] for sid in ids])
    assert len(set(ix)) == 1912 and data["valid"][ix].all()
    assert len(set(cal["ids"])) == 1000 and set(ids).isdisjoint(cal["ids"])
    assert set(data["session"][ix]).isdisjoint(cal["session"])
    model = source.bank / "models/B0"
    assert sha(model / "checkpoint.pt") == B0 == source.verify("B0")["parent"]
    assert read(model / "complete.json")["sha256"] == B0
    print("Fitting", len(ix), "examples", flush=True)
    gp = fit(data, ix)
    gp.feature_names_ = np.array(COLS)
    gp.target_names_ = np.array(NAMES)
    gp.checkpoint_sha256_ = B0
    m, cov = gp.predict(cx, observation=False)
    np.testing.assert_allclose(
        m, np.load(root / "B0/selected/calibration.npz")["mean"], atol=1e-8
    )
    policy = read(ORIGINAL / "primary/policy.json")
    env = from_rgb(cal["env"])
    utility = m[:, 1:] @ np.array(policy["utility_weights"])
    reference = np.sort(utility)
    rank = sum(
        np.searchsorted(reference, utility, side) for side in ("left", "right")
    ) / (2 * len(utility))
    mu = m[:, 0].clip(0, 1)
    noise = gp.noise_variance * gp.y_scale_[0] ** 2
    sd = np.sqrt(cov[:, 0, 0].clip(0) + noise)
    residual = (cal["y"][:, 0] - mu) / sd
    info = 0.5 * np.log1p(cov[:, 0, 0].clip(0) / noise)
    score = np.where(mu < env["review_threshold"], rank, 0)
    entry = float(np.quantile(score, 0.8, method="higher"))
    assert entry > 0
    print("Entry", entry, sum(score >= entry), flush=True)
    folder = destination / "primary"
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copytree(
        ORIGINAL / "primary/environment", folder / "environment", dirs_exist_ok=True
    )
    shutil.copyfile(ORIGINAL / "primary/policy.json", folder / "policy.json")
    dump(
        folder / "calibration.json",
        dict(
            reference=reference,
            interval=np.quantile(residual, [0.05, 0.95]),
            entry=entry,
            exit=0.9 * entry,
            audit_nats=np.quantile(info, 0.95),
            cal_valid_iou=len(cal["ids"]),
        ),
    )
    path = folder / "joint_gp.npz"
    gp.save(path)
    manifest = read(ORIGINAL / "primary/bundle_manifest.json")
    manifest["version"] = "b0-demo-30m-1"
    manifest["perception_identity"] = dict(
        schema_version="curve-b0-scratch-1",
        kind="from_scratch",
        checkpoint_sha256=B0,
        parent_sha256=None,
        training_range_m=40,
        training_receipt_sha256=sha(model / "complete.json"),
    )
    definition = manifest["review_target_definition"]
    manifest["training_rgb_input_transform"] = {
        "source": "frozen GP22 B0 features, offline 30 m study",
        "live": "Camera-1 RGB, JPEG Q90",
    }
    definition["lane_iou"] = "30 m valid lane IoU, corrected GT"
    manifest["review_target_definition_sha256"] = hashlib.sha256(
        json.dumps(definition, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    manifest["artifact_sha256"] = {
        k: sha(folder / k) for k in manifest["artifact_sha256"]
    }
    manifest["scope"] = "B0 research demo only, 30 m quality targets"
    dump(folder / "bundle_manifest.json", manifest)
    for name in ["recording_policy.json", "exploration_policy.json"]:
        cfg = read(ORIGINAL / name)
        cfg.update(
            perception_checkpoint_sha256=B0,
            bundle_manifest_sha256=sha(folder / "bundle_manifest.json"),
        )
        if name.startswith("recording"):
            cfg.update(entry_score=entry, exit_score=0.9 * entry)
        else:
            cfg.update(
                information_gain_threshold_nats=np.quantile(info, 0.95), enabled=False
            )
        dump(destination / name, cfg)
    review = B0Review(folder)
    result = review.predict(cx, cal["env"])
    np.testing.assert_allclose(score, result["review_score"], atol=1e-8)
    dump(destination / "members.json", dict(fit=ids, cal=cal["ids"]))
    test = np.load(root / "B0/fixed_test.npz")
    assert str(test["parent"]) == B0 and set(test["ids"]).isdisjoint(
        set(ids) | set(cal["ids"])
    )
    truth, valid, flags = archived_labels(source, "B0", "fixed_test", len(test["ids"]))
    pred = review.model.predict_mean(test["x"])
    np.testing.assert_allclose(
        pred, np.load(root / "B0/fixed_test-selected-moments.npz")["mean"], atol=1e-8
    )
    summary = dict(
        checkpoint=B0,
        fit=len(ids),
        calibration=len(cx),
        fit_positives=data["y"][ix, 1:].sum(0),
        cal_positives=cal["y"][:, 1:].sum(0),
        entry=entry,
        exit=0.9 * entry,
        cal_trigger_count=sum(score >= entry),
        test=len(truth),
        test_finite_iou=np.isfinite(truth[:, 0]).sum(),
        test_spatial_eligible=valid.sum(),
        test_positives=truth[:, 1:].sum(0),
        iou_mae=np.nanmean(abs(truth[:, 0] - pred[:, 0].clip(0, 1))),
    )
    dump(destination / "validation.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("runs", "outputs", "destination"):
        parser.add_argument("--" + name, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
