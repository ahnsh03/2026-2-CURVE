"""Protect the deployed GP's conditional IoU gate and its finite-budget replay."""
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from quality_estimation.joint_review import load_review

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'models/review/gp-cumulative-joint28-20261208/primary'


class JointStreamReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gp = load_review(BUNDLE)

    def test_shared_model_gate_priority_and_backfill(self):
        mean = np.tile([.60, .9, .4, .5], (4, 1))
        # An estimate exactly at the OOD cutoff is outside the strict gate.
        cov = np.repeat(np.eye(4)[None] * .01, 4, axis=0)
        env = dict(environment_cluster=np.array([0, 2, 3, 4]),
                   environment_ood=np.array([False, False, False, True]))
        with patch.object(self.gp.model, 'predict', return_value=(mean, cov)), \
             patch.object(self.gp.environment, 'predict', return_value=env):
            pred = self.gp.predict(np.zeros((4, 28)), np.zeros((4, 12)))
        np.testing.assert_array_equal(pred['quality_below_cutoff'], [False, True, True, False])
        np.testing.assert_allclose(pred['review_threshold'], [.50, .70, .70, .60])
        np.testing.assert_allclose(pred['quality_latent_sd'], .1)
        self.assertEqual(pred['review_score'][0], 0)
        self.assertGreater(pred['review_score'][1], 0)
        selected, _, details = self.gp.select_with_features(['a','c','b','d'], pred, 3, None)
        self.assertEqual(selected.tolist(), [2, 1, 3])
        self.assertEqual(details['reasons'], ['gated_utility','gated_utility','budget_backfill'])

    def test_parent_selector_cannot_be_used_for_child(self):
        parent = dict(self.gp.identity, checkpoint_sha256='811ea44ca9b6da505759c4be6e9d283fed308b0460873c085936070196169644')
        with self.assertRaisesRegex(ValueError, 'does not match perception'):
            load_review(BUNDLE, perception_identity=parent)


class SharedGP22Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import json
        from quality_estimation.event_runtime import event_runtime

        cls.spec, cls.paths = event_runtime(ROOT / 'models/online/current.json')
        cls.review = load_review(cls.paths['review_root'] / 'primary',
                                 perception_identity=cls.spec['perception_identity'])
        cls.offline = json.loads((ROOT / 'config/curve_offline_gp.json').read_text())

    def test_model_and_recording_policy_match_shared_recipe(self):
        import json
        from quality_estimation.gp22_features import COLUMNS

        self.assertEqual(self.offline['profile'], 'selected')
        self.assertEqual(self.offline['columns'], list(COLUMNS))
        self.assertEqual(self.review.columns, self.offline['columns'])
        self.assertEqual(len(self.review.model.X_), 1912)
        for key, expected in self.offline['gp'].items():
            self.assertEqual(getattr(self.review.model, key), expected)
        self.assertEqual(len(self.review.reference), 1000)
        gate = json.loads(self.paths['event_policy'].read_text())
        audit = json.loads(self.paths['exploration_policy'].read_text())
        cal = json.loads((self.review.root / 'calibration.json').read_text())
        self.assertEqual(gate['entry_score'], cal['entry'])
        self.assertEqual(gate['exit_score'], cal['exit'])
        self.assertEqual(audit['information_gain_threshold_nats'], cal['audit_nats'])

    def test_frozen_appearance_changes_gate_but_not_estimated_iou(self):
        env = dict(environment_cluster=np.array([0, 1, 2, 3, 4, 0]),
                   environment_ood=np.array([False] * 5 + [True]))
        mean = np.tile([.61, .9, .4, .5], (6, 1))
        cov = np.repeat(np.eye(4)[None] * .01, 6, axis=0)
        with patch.object(self.review.model, 'predict', return_value=(mean, cov)), \
             patch.object(self.review.environment, 'predict', return_value=env):
            pred = self.review.predict(np.zeros((6, 22)), np.zeros((6, 12)))
        np.testing.assert_allclose(pred['estimated_iou'], .61)
        np.testing.assert_array_equal(pred['quality_below_cutoff'], [0, 0, 1, 1, 1, 0])
        np.testing.assert_array_equal(pred['review_threshold'], [.5, .5, .7, .7, .7, .6])
        self.assertEqual(self.review.environment.centers.shape, (5, 8))

    def test_replay_selects_the_recorded_bundle(self):
        import json
        from quality_estimation.runtime_catalog import resolve_replay_runtime

        for spec in (self.spec, json.loads((ROOT / 'models/online/gp-cumulative-joint28-20261208.json').read_text())):
            resolved = resolve_replay_runtime(dict(
                bundle_manifest_sha256={'primary': spec['bundle_manifest_sha256']},
                perception_identity=spec['perception_identity']))
            self.assertEqual(resolved['review_root'], spec['review_root'])
