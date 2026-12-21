"""Small numerical checks without any test-set labels."""

import unittest

import numpy as np
from role_gp import estimate, objective, predict
from scipy.optimize import approx_fprime

from quality_estimation.spatial_gp import SpatialQualityGP


class TestGroupGP(unittest.TestCase):
    def test_gradient(self):
        rng = np.random.default_rng(88)
        x = rng.normal(size=(50, 7))
        y = rng.normal(size=50)
        groups = np.array([0, 0, 0, 1, 1, 2, 3])
        p = rng.normal(size=4) / 3

        def f(t):
            return objective(t, x, y, groups)

        np.testing.assert_allclose(
            f(p)[1], approx_fprime(p, lambda t: f(t)[0], 1e-7), atol=2e-5
        )

    def test_mean(self):
        rng = np.random.default_rng(14)
        x = rng.normal(size=(210, 11))
        x[:, 2] = 1
        y = rng.random(210)
        t = rng.normal(size=(100, 11))
        gp = SpatialQualityGP().fit(x, y)
        fit, stats = estimate(x, y)
        np.testing.assert_allclose(
            predict(fit, t), gp.predict_mean(t)[:, 0].clip(0, 1), atol=1.0e-10
        )
        self.assertTrue(stats["success"])

    def test_group_permutation(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(60, 6))
        y = rng.random(60)
        a, _ = estimate(x, y, [0, 0, 1, 1, 2, 2])
        b, _ = estimate(x, y, [2, 2, 0, 0, 1, 1])
        np.testing.assert_allclose(predict(a, x), predict(b, x), atol=1.0e-6)


if __name__ == "__main__":
    unittest.main()
