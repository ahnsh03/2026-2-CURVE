"""Standalone, read-only GPU worker for the 15K B0 demo. NDJSON over a local pipe."""

from collections import OrderedDict
from pathlib import Path
import base64
import json
import sys
import uuid

import cv2
import torch

from common.bridge import load_target_model, sha256_file
from b0_review import B0Review, B0
from quality_estimation.live_service import LiveGPScorer
from quality_estimation.review_features import ReviewFeatures
from quality_estimation.shadow_worker import PersistentReviewScorer


class DemoScorer(LiveGPScorer):
    def __init__(self, model_dir, bundle):
        receipt = json.loads((model_dir / "complete.json").read_text())
        review = self.review = B0Review(bundle)
        checkpoint = model_dir / "checkpoint.pt"
        expected = B0
        assert (
            review.identity["checkpoint_sha256"]
            == sha256_file(checkpoint)
            == receipt["sha256"]
            == expected
        )
        assert (
            sha256_file(model_dir / "complete.json")
            == review.identity["training_receipt_sha256"]
        )
        self.joint_display = True
        self.scene_monitor = None
        self.scorer = self
        self.device = torch.device("cuda")
        self.perception = load_target_model(checkpoint, self.device, weights="model")
        self.perception.model.eval()
        self.columns = list(dict.fromkeys(review.columns + review.environment.columns))
        self.lookup = {n: i for i, n in enumerate(self.columns)}
        self.features = ReviewFeatures(
            review.profile, self.columns, self.device, use_gp22=True
        )
        self.histories, self.pending = OrderedDict(), OrderedDict()
        digest = sha256_file(bundle / "bundle_manifest.json")
        self.identity = review.identity
        self.bundle_hashes = {"primary": digest}
        self.context = dict(
            version="b0-research-pipe-1",
            service_instance_id=uuid.uuid4().hex,
            perception_identity=review.identity,
            bundle_manifest_sha256=digest,
            perception_release="15000-30M-BASE",
            quality_columns=22,
            review_columns=22,
            review_policy=review.policy,
            review_policy_sha256=sha256_file(bundle / "policy.json"),
            review_target_names=review.error_names,
            scene_monitor_sha256=digest,
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            uses_ground_truth=False,
            emits_vehicle_commands=False,
            automatic_training_admission=False,
        )

    take = PersistentReviewScorer.take


def respond(obj):
    print(
        "CURVE " + json.dumps(obj, allow_nan=False, separators=(",", ":")), flush=True
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    model = DemoScorer(Path(sys.argv[1]), Path(sys.argv[2]))
    respond(model.context)
    for line in sys.stdin:
        key, session, data = json.loads(line)
        if data:
            respond(model.score(base64.b64decode(data), key, session))
        else:
            respond(model.commit(key, session))
