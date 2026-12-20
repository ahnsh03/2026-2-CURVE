"""Isolated B2-5C + B2-GP22 worker. RGB in, no simulator or vehicle I/O."""

import base64
import hashlib
import json
import os
import sys
import uuid
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from archive_input import check, read, sha
from b2_features import B2Features
from b2_runtime import GraphPerception, ReceiptWindow
from eval_pair import load_net
from infer import GP, ID, LIVE, POLICY, ROOT, load_gp

from quality_estimation.compact_environment import CompactSceneEnvironment
from quality_estimation.gp22_features import COLUMNS
from quality_estimation.joint_review import JointReview
from quality_estimation.live_service import LiveGPScorer
from quality_estimation.shadow_worker import PersistentReviewScorer
from quality_estimation.spatial_features import SpatialProfile
from quality_estimation.spatial_gp import SpatialQualityGP

# Bound to the 30 m replay, with the original whole-frame loader left untouched.
SEALED = "8d3c8da025c99af80bd5c621477510b6a5b08dcf1873a86e84a24ca46ab01a0c"
FROZEN_MANIFEST = "8c075c993dde2536d636ab0bc842ed1407f0c8f18b16f3feb063339bc43755a6"
DEMO_MANIFEST = "bf56e829dbbee8e5a1eca735a0be8f1a08f6646ed728b95d14d2818b6b875984"
AUDIT_TEMPLATE = "13c08bcdb95873df3c8c9effcd3d384e92581dbd8ac06d385defa5c4137e2a9d"
RULES = Path("/rules/candidate_policy.json")


class B2Review:
    predict = JointReview.predict

    def __init__(self, rules):
        check(
            sha(RULES) == SEALED
            and rules["identity"] == ID
            and rules["screen"] == POLICY,
            "B2 policy",
        )
        check(
            ID["marking_classes"] == 5 and ID["range_m"] == 30 and ID["name"] == "B2",
            "B2 target",
        )
        self.profile = SpatialProfile.load()
        self.environment = CompactSceneEnvironment(LIVE / "environment")
        self.columns = list(COLUMNS)
        self.quality_take = list(range(len(COLUMNS)))
        self.policy = rules["screen"]
        self.cutoffs = np.array(self.policy["cutoffs"])
        self.weights = np.array(self.policy["utility_weights"])
        self.entry = rules["entry_score"]
        self.interval = np.array(read(GP / "calibration.json")["interval"])
        # The published demo contains only the sorted calibration scores, no row IDs or labels.
        compact = GP / "reference.json"
        if compact.is_file():
            self.calibration_file = compact
            self.expected_manifest = DEMO_MANIFEST
            ref = read(compact)
            check(
                ref["source_sha256"] == ID["cal_rows_sha256"]
                and sha(GP / "joint_gp.npz") == ID["gp_sha256"]
                and sha(GP / "calibration.json") == ID["calibration_sha256"],
                "B2 inference artifacts",
            )
            self.model = SpatialQualityGP.load(GP / "joint_gp.npz")
            self.reference = np.asarray(ref["sorted_utility"], dtype=float)
        else:
            self.calibration_file = GP / "GP_cal.npz"
            self.expected_manifest = FROZEN_MANIFEST
            self.model = load_gp()
            with np.load(self.calibration_file) as ref:
                check(
                    str(ref["checkpoint"]) == ID["checkpoint_sha256"]
                    and ref["columns"].tolist() == self.columns
                    and ref["mean"].shape == (1000, 4),
                    "B2 calibration",
                )
                self.reference = np.sort(ref["mean"][:, 1:] @ self.weights)
        self.error_names = self.model.target_names_[1:].tolist()
        check(
            len(self.model.X_) == 1912
            and len(self.columns) == 22
            and self.model.feature_names_.tolist() == self.columns
            and self.model.target_names_.tolist()
            == ["lane_iou_30m", "near_error", "far_error", "upper_hood_fp"]
            and str(self.model.checkpoint_sha256_) == ID["checkpoint_sha256"]
            and self.reference.shape == (rules["calibration_rows"],)
            and np.all(np.diff(self.reference) >= 0)
            and str(self.model.regions_sha256_) == self.profile.regions_sha256
            and np.isfinite(self.reference).all()
            and self.interval.shape == (2,),
            "B2 support",
        )


class B2Scorer(LiveGPScorer):
    take = PersistentReviewScorer.take

    def __init__(self):
        self.rules = read(RULES)
        self.review = review = B2Review(self.rules)
        net, digest = load_net(ID["recorded_id"])
        check(
            digest == ID["checkpoint_sha256"]
            and sha(Path("/runout/protocol.json")) == ID["protocol_sha256"],
            "B2-5C trial",
        )
        self.joint_display = True
        self.scene_monitor = None
        self.scorer = self
        self.device = torch.device("cuda")
        graph = os.getenv("B2_CUDA_GRAPH", "1")
        check(graph in ("0", "1"), "expected B2_CUDA_GRAPH=0 or 1")
        self.perception = SimpleNamespace(
            model=GraphPerception(net) if graph == "1" else net
        )
        self.columns = list(dict.fromkeys(review.columns + review.environment.columns))
        self.lookup = {name: i for i, name in enumerate(self.columns)}
        self.features = B2Features(review.profile, self.columns, self.device)
        self.histories, self.pending = OrderedDict(), OrderedDict()
        self.identity = {
            "checkpoint_sha256": digest,
            "name": ID["perception_id"],
            "protocol_sha256": ID["protocol_sha256"],
            "marking_classes": 5,
            "range_m": 30,
        }
        files = [
            LIVE / "environment" / k
            for k in ["environment_manifest.json", "compact_state.npz"]
        ]
        files.extend(
            [
                LIVE / "policy.json",
                ROOT / "config/b2_models.json",
                RULES,
                GP / "calibration.json",
                GP / "joint_gp.npz",
                review.calibration_file,
            ]
        )
        self.manifest = {
            "artifacts": {p.name: sha(p) for p in files},
            "perception_identity": self.identity,
            "features": review.columns,
            "targets": review.model.target_names_.tolist(),
        }

        bound = hashlib.sha256(
            json.dumps(self.manifest, sort_keys=True).encode()
        ).hexdigest()
        check(
            bound == review.expected_manifest,
            "B2 weights, environment or calibration changed",
        )
        self.bundle_hashes = {"primary": bound}
        self.context = {
            "version": "b2-research-30m-1",
            "service_instance_id": uuid.uuid4().hex,
            "perception_identity": self.identity,
            "perception_release": "B2-5C / 30m",
            "bundle_manifest_sha256": bound,
            "scene_monitor_sha256": bound,
            "review_target_names": review.error_names,
            "quality_target": self.manifest["targets"][0],
            "quality_columns": 22,
            "review_columns": 22,
            "review_policy": review.policy,
            "review_policy_sha256": sha(LIVE / "policy.json"),
            "uses_ground_truth": False,
            "emits_vehicle_commands": False,
            "automatic_training_admission": False,
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
        }
        self.gate, self.audit = self.policies()

    def policies(self):
        keys = [
            "entry_score",
            "exit_score",
            "consecutive_frames",
            "exit_consecutive_frames",
            "continuous_failure_recording",
            "cooldown_seconds",
            "maximum_prediction_gap_seconds",
            "calibration_rows",
        ]
        binding = {
            "perception_checkpoint_sha256": ID["checkpoint_sha256"],
            "bundle_manifest_sha256": self.context["bundle_manifest_sha256"],
            "automatic_training_admission": False,
            "uses_online_ground_truth": False,
        }
        gate = {
            **binding,
            **{k: self.rules[k] for k in keys},
            "version": "review-recording-policy-1",
            "review_policy_sha256": self.context["review_policy_sha256"],
        }
        template = LIVE.parent / "exploration_policy.json"
        check(sha(template) == AUDIT_TEMPLATE, "GT audit recording template changed")
        audit = {
            **read(template),
            **binding,
            "information_gain_threshold_nats": self.rules["info_p95"],
        }
        check(
            audit["pending_anchor_limit"] == 16
            and not audit["declares_perception_failure"],
            "GT audit",
        )
        return gate, audit


def initialize():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    return B2Scorer()


def respond(row):
    print(
        "CURVE " + json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True
    )


def main():
    model = initialize()
    if sys.argv[1:] == ["--example"]:
        data = cv2.imread(str(ROOT / "models/examples/front.png"))
        check(data is not None and data.shape == (720, 1280, 3), "front camera example")
        ok, jpeg = cv2.imencode(".jpg", data, [cv2.IMWRITE_JPEG_QUALITY, 90])
        check(ok, "example JPEG")
        row = model.score(jpeg.tobytes(), "example", "demo")
        pred = row["prediction"]
        mask = cv2.imdecode(
            np.frombuffer(base64.b64decode(row["marking_class_mask_png"]), np.uint8), 0
        )
        check(mask.shape == (360, 640) and mask.max() < 5, "B2 marking output")
        respond(
            dict(
                model=ID["perception_id"],
                gp=ID["quality_id"],
                estimated_lane_iou_30m=pred["estimated_iou"],
                cutoff=pred["effective_predicted_IoU_cutoff"],
                review_score=pred["review_score"],
                information_gain_nats=row["acquisition"]["information_gain_nats"],
                marking_pixels=np.bincount(mask.ravel(), minlength=5).tolist(),
                bundle_manifest_sha256=row["bundle_manifest_sha256"],
            )
        )
        return
    respond(
        {
            **model.context,
            "rules": model.rules,
            "manifest": model.manifest,
            "recording_policy": model.gate,
            "exploration_policy": model.audit,
        }
    )
    receipts = ReceiptWindow()
    for line in sys.stdin:
        key, session, data = json.loads(line)
        if data is None:
            respond(receipts.confirm(model, key, session))
        else:
            row = model.score(base64.b64decode(data, validate=True), key, session)
            receipts.remember(model, key, session)
            respond(row)


if __name__ == "__main__":
    main()
