"""Fast offline checks with no archive, GPU, model download or held-out images."""

import random
import unittest

import numpy as np

from scratch_eval import HOURS, aggregate, summary
from scratch_plan import cycle, distance, verify_splits


class ScratchTests(unittest.TestCase):
    def test_round_robin(self):
        rows = [dict(road=i // 6, session=i // 2) for i in range(24)]
        ix = cycle(rows, range(24), random.Random(7))
        self.assertEqual(sorted(ix), list(range(24)))
        for start in range(0, 24, 4):
            self.assertEqual(len({rows[i]["road"] for i in ix[start : start + 4]}), 4)
        self.assertEqual(len({rows[i]["session"] for i in ix[:12]}), 12)

    def test_leakage(self):
        a = dict(session="s1", road="r1", rgb="x", pixel="a", x=0, y=0)
        b = dict(session="s2", road="r2", rgb="y", pixel="b", x=18, y=24)
        with self.assertRaises(ValueError):
            distance([a], [b])
        b["x"] = 18.01
        verify_splits(dict(a=[a], b=[b]))
        for key in ("session", "road", "rgb", "pixel"):
            with self.assertRaises(ValueError):
                verify_splits(dict(a=[a], b=[dict(b, **{key: a[key]})]))

    def test_pooled_and_macro(self):
        self.assertEqual(sorted(sum(HOURS, [])), list(range(24)))
        c = np.zeros((144, 32), np.int64)
        for w in range(6):
            for hours in HOURS:
                r = c[24 * w + hours[0]]
                r[[24, 28, 29]] = 1
        c[0, 4] = 9
        r = aggregate(c, np.zeros((4, 32), np.int64))
        self.assertAlmostEqual(r["macro_sign_iou"], 17.1 / 18)
        self.assertAlmostEqual(r["pooled"]["road_sign_iou"], 18 / 27)
        self.assertEqual(r["pooled"]["drivable_iou"], 1.0)
        self.assertIsNone(summary(np.zeros(32, np.int64)))
        self.assertEqual(r["defined_groups"], 18)
        c[0] = 0
        self.assertEqual(aggregate(c, np.zeros((4, 32), np.int64))["defined_groups"], 17)

    def test_empty(self):
        r = np.zeros(32, np.int64)
        r[29:] = [8, 4, 1]
        self.assertEqual(summary(r)["false_alarm_rate"], 0.25)
        self.assertIsNone(summary(r)["road_sign_iou"])

    def test_ledger_rewind(self):
        import csv
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from scratch import ledger

        with TemporaryDirectory() as d:
            path = Path(d) / "train_metrics.csv"
            ledger(path, 0)
            with path.open("a") as f:
                f.write("500,1,500,0.0003,0.5,15,1100\n600,1,600,0.0003,0.5,15,1100\n")
            ledger(path, 500)
            with path.open() as f:
                self.assertEqual([int(r["step"]) for r in csv.DictReader(f)], [500])

    def test_sampling_full_plan_and_bad_quota(self):
        from scratch_plan import schedule

        rows = [
            dict(idx=c * 144 + j, cell=c, px=0, road=j % 3, session=j % 6)
            for c in range(144)
            for j in range(144)
        ]
        alloc = {
            c: dict(
                unique_candidates=144,
                known_ge100=0,
                planned_exposures=2016,
                **{f"epoch_{i:02d}": 144 for i in range(1, 15)},
            )
            for c in range(144)
        }
        order, freq = schedule(rows, alloc)
        self.assertEqual(order.shape, (14, 20736))
        self.assertEqual(freq, {14: 20736})
        self.assertTrue(np.array_equal(order, schedule(rows, alloc)[0]))
        alloc[0]["epoch_01"] = 145
        with self.assertRaises(ValueError):
            schedule(rows, alloc)

    def test_report_without_holdouts(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from scratch_report import report
        from scratch_plan import EPOCHS, TEST

        cells = np.zeros((144, 32), dtype=np.int64)
        cells[:, [0, 6, 12, 18, 24, 28, 29]] = 1
        stats = aggregate(cells, cells[:4])
        stats["baseline"] = {"frames": 144, "lane_iou": 1.0}
        with TemporaryDirectory() as d:
            path = Path(d)
            for epoch in range(1, EPOCHS + 1):
                (path / f"dev-{epoch:02d}.json").write_text(json.dumps({"dev_road": stats}))
            (path / "complete.json").write_text('{"best_epoch":1}')
            (path / "train_metrics.csv").write_text("step,loss\n100,2\n200,1\n")
            for role in TEST:
                (path / (role.replace("_", "-") + ".json")).write_text(json.dumps(stats))
            report(path)
            for name in ["curves.png", "environment.png", "comparison.csv"]:
                self.assertGreater((path / name).stat().st_size, 100)
