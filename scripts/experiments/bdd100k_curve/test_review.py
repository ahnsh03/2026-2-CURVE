"""Synthetic checks independent of recorded BDD outcomes."""

import unittest

import numpy as np
from medium_rank import overlap
from review_gp import infer, regress
from review_labels import acquire
from review_paired import ranked_hits
from review_score import assess
from role_gp import NOISE, WIDTH, kernel, predict
from role_rank import order
from scipy.linalg import solve


class Tests(unittest.TestCase):
    def test_empty(self):
        t = np.array([[0, 0, 0], [0, 0, 5], [1, 1, 2], [2, 0, 1], [0, 9, 0]])
        y = overlap(t)
        self.assertTrue(np.isnan(y[0]))
        stats = assess(y, y < 0.25, np.array([1, 1, 0, 0, 0]), np.ones(5, bool))
        self.assertEqual(
            (stats["hits"], stats["selected"], stats["low"], stats["defined"]),
            (1, 2, 2, 4),
        )
        self.assertEqual(stats["precision"], 0.5)
        self.assertEqual(stats["recall"], 0.5)

    def test_posterior(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(55, 11))
        y = rng.uniform(size=55)
        y[4] = np.nan
        g = regress(x, y, 11)
        mu, sd = infer(g, x, True)
        np.testing.assert_allclose(mu.clip(0, 1), predict(g, x))
        z = g["xtrain"]
        mat = kernel(z, z)[0] + np.eye(len(z)) * NOISE
        phi = kernel(z, (x[:, g["keep"]] - g["mean"]) / g["std"] / g["length"])[0]
        expected = 1 - np.diag(phi.T @ solve(mat, phi, assume_a="pos"))
        np.testing.assert_allclose(sd, np.sqrt(expected) * g["y_std"], atol=1e-12)

    def test_greedy(self):
        x = np.random.default_rng(101).normal(size=(40, 11))
        draw = acquire(x, 42, limit=20, start=8)
        raw = x[draw[:8]]
        z = (x - raw.mean(0)) / raw.std(0) / (WIDTH * np.sqrt(11))
        for i in range(8, 20):
            selected = z[draw[:i]]
            v = kernel(z, selected)[0]
            a = kernel(selected, selected)[0] + NOISE * np.eye(i)
            var = 1.0 - (v @ solve(a, v.T, assume_a="pos")).diagonal()
            var[draw[:i]] = -1.0
            self.assertEqual(draw[i], np.argmax(var))

    def test_bootstrap(self):
        w = np.array([[0, 3, 1, 0, 1], [1, 1, 1, 2, 0], [3, 1, 0, 0, 1]])
        ix = np.array([4, 3, 2, 1, 0])
        low = np.array([True, True, False, False, False])
        b = np.array([2, 2, 2])
        data = [low[np.repeat(ix, row[ix])[:k]].sum() for row, k in zip(w, b)]
        np.testing.assert_array_equal(data, ranked_hits(w, ix, b, low))

    def test_ties(self):
        np.testing.assert_array_equal(
            order(np.ones(3), np.array(["z", "x", "y"])), [3, 1, 2]
        )


if __name__ == "__main__":
    unittest.main()
