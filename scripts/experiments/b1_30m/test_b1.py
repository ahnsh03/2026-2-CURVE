"""Regression tests for the 30 m foreground-only range filter, including the 4C control."""

import unittest
import zlib

import numpy as np
import torch

from inputs import spec, training_targets
from side_radius import SideRecipe
from radius_report import condition
from masks import (
    IGNORE,
    GRID,
    Recipe,
    control,
    grid_from_bytes,
    grid_planes,
    letterbox,
    targets,
)
from twinlite_morai import (
    MaskedTwinLiteLoss,
    ROAD_MARKING_TASK,
    ROAD_MARKING_5C_TASK,
    task_from_checkpoint,
    task_from_training_heads,
)


class B1Tests(unittest.TestCase):
    def test_side_radius_vehicle_origin_and_boundary(self):
        recipe = SideRecipe.__new__(SideRecipe)
        recipe.cameras = {"front": {"size": [5, 1]}}
        d = np.array([[0, 76, 77, 30, 30]], "u1")
        self.assertTrue(
            np.array_equal(recipe.inside(d, "front"), Recipe.inside(recipe, d, "front"))
        )
        recipe.xy = lambda depth, view: (
            np.array([[0, -30, -30.001, 18, 24]]),
            np.array([[0, 0, 0, 24, 24]]),
        )
        self.assertEqual(
            recipe.inside(d, "left").tolist(), [[False, True, False, True, False]]
        )

    def test_mirrored_rig_keeps_close_rear_points(self):
        recipe = SideRecipe.__new__(SideRecipe)
        recipe.cameras = {
            name: dict(
                xyz=[1.15, s * 0.65, 1.2],
                rpy=[0, 10, s * 70],
                size=[640, 480],
                h_fov=130,
                max_depth=100,
            )
            for name, s in (("left", 1), ("right", -1))
        }
        recipe.cameras["front"] = dict(xyz=[1.9, 0, 1.2], rpy=[0, 10, 0])
        d = np.full((480, 640), 14, "u1")
        xl, yl = recipe.xy(d, "left")
        xr, yr = recipe.xy(d, "right")
        np.testing.assert_allclose(xl[:, 1:], xr[:, :0:-1])
        np.testing.assert_allclose(yl[:, 1:], -yr[:, :0:-1])
        self.assertLess(xl[240, 80], 0)
        self.assertFalse(Recipe.inside(recipe, d, "left")[240, 80])
        self.assertTrue(recipe.inside(d, "left")[240, 80])
        self.assertTrue(recipe.inside(d, "right")[240, 560])

    def test_unconfirmed_hours_are_not_strict_samples(self):
        self.assertIsNone(condition("kcity_drive_001")[1])
        self.assertIsNone(condition("demo_comp_sample_sunny_sim_unknown_wheel")[1])
        self.assertEqual(
            condition("demo_comp_sample_foggy_sim5pm_wheel"), ("Foggy", 17, "recorded")
        )
        with self.assertRaises(ValueError):
            condition("demo_comp_sample_rainy_sim5pm_wheel")

    def test_boundary_and_missing_depth(self):
        recipe = Recipe.__new__(Recipe)
        recipe.cameras = {"front": {"size": [5, 6]}}
        depth = np.tile(np.array([0, 1, 76, 77, 255], dtype="u1"), (6, 1))
        raw = np.repeat(np.array([0, 1, 2, 3, 4, 255], dtype="u1")[:, None], 5, axis=1)
        train, ev = targets(raw, recipe.inside(depth, "front"))
        self.assertEqual(train[0].tolist(), [0] * 5)
        for k in range(1, 5):
            self.assertEqual(train[k].tolist(), [IGNORE, k, k, IGNORE, IGNORE])
        self.assertTrue(np.all(train[5] == IGNORE))
        self.assertFalse(ev[5].any())
        self.assertEqual(ev[:5].sum(), 10)
        self.assertEqual(control(train)[4].tolist(), [IGNORE, 0, 0, IGNORE, IGNORE])

    def test_padding(self):
        for shape, count in [((720, 1280), 640 * 360), ((480, 640), 512 * 384)]:
            self.assertEqual(letterbox(np.ones(shape, "u1")).sum(), count)

    def test_roundtrip_and_independent_drivable(self):
        train = np.tile(np.array([1, 2, 3, 4, 0, 255, 0, 0], "u1"), (384, 80))
        valid = train != 255
        old = np.where(valid, control(train) | 4, 0).astype("u1") | 24
        grid = grid_planes(train, valid, old)
        x = zlib.compress(grid)
        for c in [4, 5]:
            g = grid_from_bytes(x, c)
            self.assertEqual(g[0, 0, 3], 4 if c == 5 else 0)
            self.assertEqual(g[1, 0, 5], 0)
            self.assertTrue((g[3:5] == 1).all())
            self.assertTrue((g[0] < c).all())
            self.assertTrue(np.array_equal(g[1:], grid[1:]))
        with self.assertRaises(ValueError):
            grid_planes(train, valid, old ^ 4)

    def test_no_penalty_for_distant_markings(self):
        raw = np.array([[1, 2, 3, 4, 0, 0, 1, 2, 3, 4]], dtype="u1")
        train, ev = targets(raw, np.array([[False] * 5 + [True] * 5]))
        for c in [4, 5]:
            planes = torch.zeros((1, 6, 1, 10), dtype=torch.uint8)
            planes[0, 0] = torch.from_numpy(
                np.where(train == 255, 0, train if c == 5 else control(train))
            )
            planes[0, 1] = torch.from_numpy(train != 255)
            planes[0, 2] = torch.from_numpy(ev)
            planes[:, 4] = 1
            y, mask = training_targets(planes)
            logits = torch.zeros(1, c, 1, 10, requires_grad=True)
            criterion = MaskedTwinLiteLoss(task_spec=spec(c))
            losses = criterion((torch.zeros(1, 2, 1, 10), logits), y, mask)
            for name in ["road_marking_focal", "road_marking_tversky"]:
                (grad,) = torch.autograd.grad(losses[name], logits, retain_graph=True)
                self.assertTrue((grad[..., :4] == 0).all())
                self.assertGreater(grad[..., 4].abs().sum().item(), 0)

    def test_checkpoint_spec(self):
        self.assertEqual(
            task_from_training_heads(("drivable", "road_marking")), ROAD_MARKING_TASK
        )
        for t in [ROAD_MARKING_TASK, ROAD_MARKING_5C_TASK]:
            self.assertEqual(task_from_checkpoint({"task_spec": t.as_dict()}), t)
        for case in ("order", "count", "name"):
            bad = ROAD_MARKING_5C_TASK.as_dict()
            if case == "order":
                bad["class_names"]["road_marking"].reverse()
            elif case == "count":
                bad["class_counts"]["road_marking"] = 4
            else:
                bad["name"] = ROAD_MARKING_TASK.name
            with self.assertRaises(ValueError):
                task_from_checkpoint({"task_spec": bad})

    def test_geometry_drift_refused(self):
        with self.assertRaises(ValueError):
            targets(np.zeros(GRID, "u1"), np.ones((360, 640), bool))
        with self.assertRaises(ValueError):
            spec(6)


if __name__ == "__main__":
    unittest.main()
