import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from review_rules import (
    BUDGETS,
    WEIGHTS,
    entry_exit,
    information,
    order,
    percentiles,
    plans,
)


class RuleTests(unittest.TestCase):
    def test_ties_cutoff_and_clipping(self):
        ids = np.array(["c", "b", "a", "d"])
        rows = np.array(
            [[0.3, 1, 0, 0], [0.2, 1, 0, 0], [0.5, 4, 0, 0], [1.1, -1, 0, 0]]
        )
        idx, s = order(ids, rows, rows, WEIGHTS["near"], 0.5)
        np.testing.assert_array_equal(idx, [1, 0, 2, 3])
        np.testing.assert_allclose(s, [0.5, 0.5, 0, 0])
        np.testing.assert_allclose(
            percentiles(rows, rows, WEIGHTS["near"]), [0.5, 0.5, 0.875, 0.125]
        )
        with self.assertRaises(ValueError):
            entry_exit(np.zeros(1000))

    def test_information(self):
        cov = np.zeros((3, 4, 4))
        cov[:, 0, 0] = [-1e-18, 0.0, 1.0]
        np.testing.assert_allclose(information(cov, 1.0), [0, 0, 0.5 * np.log(2)])

    def test_exploration_is_disjoint(self):
        rng = np.random.default_rng(0)
        p = dict(
            mean=rng.random((4000, 4)),
            ids=np.arange(4000),
            cut=np.full(4000, 0.5),
            cov=rng.random((4000, 4, 4)),
        )
        lists = plans(p, p["mean"][:100], 1.0)
        self.assertEqual(len(lists), 44)
        for budget in BUDGETS:
            n = budget // 10
            for mode in ("gate_all", "rank_near_off"):
                base = lists[f"{budget}_{mode}"]
                for tail in ("info", "random"):
                    replace = lists[f"{budget}_{mode}_swap_{tail}"]
                    np.testing.assert_array_equal(base[:-n], replace[:-n])
                    self.assertEqual(len(set(replace)), budget)
                    self.assertFalse(set(replace[-n:]).intersection(base))


@unittest.skipUnless(Path("/work/sealed.json").exists(), "sealed R1 integration test")
class SealedRun(unittest.TestCase):
    def test_same_as_live_scoring_math(self):
        from archive_input import read, sha
        from infer import GP, ID, LIVE, POLICY, WORK, environment, load_gp
        from lock_review import calibration
        from score_review import verify

        from quality_estimation.compact_environment import CompactSceneEnvironment
        from quality_estimation.joint_review import JointReview
        from quality_estimation.label_acquisition import PlannedLabelHistory

        p, lists = verify()
        self.assertEqual(
            sha(Path("/runout") / ID["recorded_id"] / "checkpoint.pt"),
            ID["checkpoint_sha256"],
        )
        gp = load_gp()
        c, policy = calibration(gp)
        self.assertEqual(read(WORK / "candidate_policy.json"), policy)
        # The existing loader expects a whole-frame target. Test the numerical
        # methods on a 30 m fixture, without changing that deployment contract.
        w = np.array(WEIGHTS["all"])
        fixture = SimpleNamespace(
            model=gp,
            weights=w,
            environment=CompactSceneEnvironment(LIVE / "environment"),
            policy=POLICY,
            reference=np.sort(c["mean"][:, 1:] @ w),
            cutoffs=np.array(POLICY["cutoffs"]),
            interval=np.array(read(GP / "calibration.json")["interval"]),
            entry=policy["entry_score"],
        )
        ids, env = environment("R1")
        live = JointReview.predict(fixture, p["x"], env)
        np.testing.assert_array_equal(live["review_group"], p["group"])
        np.testing.assert_allclose(
            live["review_score"],
            order(ids, p["mean"], c["mean"], w, p["cut"])[1],
            atol=1e-9,
        )
        for budget in BUDGETS:
            picks, _, _ = JointReview.select_with_features(
                fixture, ids, live, budget, p["x"]
            )
            np.testing.assert_array_equal(picks, lists[f"{budget}_gate_all"])
        hist = PlannedLabelHistory(gp)
        self.assertAlmostEqual(
            hist.preview(p["x"][0])["information_gain_nats"],
            information(p["cov"], policy["noise"])[0],
        )
        self.assertTrue(hist.commit("a", p["x"][0]))
        self.assertLess(
            hist.preview(p["x"][0])["information_gain_nats"],
            information(p["cov"], policy["noise"])[0],
        )


if __name__ == "__main__":
    unittest.main()
