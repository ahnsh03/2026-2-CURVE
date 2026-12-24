"""Load a standalone research model without assuming the deployment model's lineage."""

import json
from pathlib import Path

import numpy as np
from quality_estimation.compact_environment import CompactSceneEnvironment
from quality_estimation.gp22_features import COLUMNS
from quality_estimation.joint_review import JointReview
from quality_estimation.spatial_features import SpatialProfile
from quality_estimation.spatial_gp import SpatialQualityGP

B0 = "848fe4ab9685bbd0f07d4335ca03cefe84cd4a806decadb5d5aaf915cd8dbc68"
NAMES = ["lane_iou_30m", "near_error", "far_error", "upper_hood_fp"]


class B0Review:
    """Use the live scoring equation and a separate B0 receipt for 30 m targets."""

    predict = JointReview.predict
    error_names = NAMES[1:]

    def __init__(self, folder):
        self.root = Path(folder)
        self.spec = json.loads((self.root / "bundle_manifest.json").read_text())
        self.identity = self.spec["perception_identity"]
        if (
            self.spec["version"] != "b0-demo-30m-1"
            or self.identity["checkpoint_sha256"] != B0
            or self.identity["parent_sha256"] is not None
        ):
            raise ValueError("Expected B0 trained from scratch")
        JointReview.verify_unchanged(self)
        self.profile = SpatialProfile.load()
        self.environment = CompactSceneEnvironment(self.root / "environment")
        self.model = SpatialQualityGP.load(self.root / "joint_gp.npz")
        self.columns = self.model.feature_names_.tolist()
        self.quality_take = list(range(len(self.columns)))
        self.policy = json.loads((self.root / "policy.json").read_text())
        self.weights = np.asarray(self.policy["utility_weights"])
        self.cutoffs = np.asarray(self.policy["cutoffs"])
        cal = json.loads((self.root / "calibration.json").read_text())
        self.reference = np.asarray(cal["reference"])
        self.interval = np.asarray(cal["interval"])
        self.entry = float(cal["entry"])
        if (
            self.columns != list(COLUMNS)
            or self.columns != self.spec["ordered_features"]
            or self.model.target_names_.tolist() != NAMES
            or len(self.model.X_) != 1912
            or str(self.model.checkpoint_sha256_) != B0
            or self.profile.regions_sha256 != self.spec["regions_sha256"]
            or self.policy["group_map"] != [0, 0, 1, 2, 2]
            or self.policy["ood_group"] != 3
            or self.weights.tolist() != [1, 0.25, 0.5]
            or self.cutoffs.tolist() != [0.5, 0.7, 0.7, 0.6]
            or self.reference.shape != (1000,)
            or not np.isfinite(self.reference).all()
            or (np.diff(self.reference) < 0).any()
            or self.interval.shape != (2,)
            or not 0 < self.entry <= 1
        ):
            raise ValueError("Unexpected B0 demo features or calibration")
