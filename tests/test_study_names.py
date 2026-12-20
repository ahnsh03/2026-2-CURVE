"""Check CURVE aliases against the original public evidence and deployed weights."""

import json
import unittest

from scripts import study_names as studies
from scripts.experiments.selection_cycle_20261126.export_public_evidence import PRIVATE


class StudyNames(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.names, cls.records = studies.catalog()

    def record(self, name):
        return self.records[self.names[studies.normalize_query(name)]]

    def test_index_covers_source_rows_and_joins_iou(self):
        self.assertEqual((studies.INDEX / "names.csv").read_text(encoding="utf-8"),
                         studies.render(self.names, self.records))
        for name, key in self.names.items():
            self.assertEqual(studies.display_name(key), name)

    def test_distinct_gp3_checkpoints_and_parent(self):
        online = self.record("20K-NEW GP3")
        paper = self.record("15K-NEW GP3")
        pooled = self.record("15K-POOL GP3")
        self.assertEqual(len({v["sha256"] for v in (online, paper, pooled)}), 3)
        self.assertEqual(self.record("20K-MV6 / CUM / GP-R3"), online)
        self.assertEqual(self.record("m-v6"), self.record("B-ASMC"))
        self.assertNotIn(studies.normalize_query("GP3"), self.names)
        for family in ("20K-NEW", "15K-NEW", "15K-POOL"):
            baseline = self.record("B-ASMC" if family == "20K-NEW" else "B0")
            for method in ("RD", "GP"):
                parent = baseline
                for rnd in range(1, 4):
                    child = self.record(f"{family} {method}{rnd}")
                    self.assertEqual(child["parent_or_scored_model_sha256"], parent["sha256"])
                    parent = child

    def test_independent_and_cumulative(self):
        for method in ("RD", "OLS", "RF", "GP"):
            shared = self.record(f"20K-NEW / IND / {method}-R1")
            self.assertEqual(shared["sha256"], self.record(f"20K-NEW {method}1")["sha256"])
            self.assertNotEqual(shared["sha256"],
                                self.record(f"20K-NEW / IND / {method}-R1 / s10000")["sha256"])
        self.assertNotIn("B0 / 15K-NEW / IND / GP-R2", self.names)
        for key, row in self.records.items():
            if row["kind"] == "review":
                baseline = self.record("B-ASMC" if key.startswith("20480-") else "B0")
                self.assertEqual(row["scored_model_id"], baseline["artifact_id"])
            if row["kind"] in {"gp_calibration", "gp_selector"}:
                source = self.record(studies.display_name(key).rsplit(" / ", 1)[0])
                self.assertEqual(row["parent_or_scored_model_sha256"], source["sha256"])

    def test_extra_round_parents(self):
        for branch, method in (("GP3→무작위 대조", "GP"), ("GP3→GP4", "GP"), ("RD3→RD4", "RD")):
            extra = self.record(f"15K-POOL / TN10K / {branch}")
            self.assertEqual(extra["parent_or_scored_model_sha256"],
                             self.record(f"15K-POOL {method}3")["sha256"])

    def test_baseline_and_deployment(self):
        self.assertEqual(self.record("B-ASMC")["sha256"],
                         "a26311b3af4e92880f632509eff3c81defc1b95135f5b463c7a08e5b6e23d24b")
        models = studies.INDEX.parents[2] / "models"
        runtime = json.loads((models / "online/current.json").read_text())
        identity = runtime["perception_identity"]
        self.assertEqual(identity["initial_checkpoint_sha256"], self.record("B-ASMC")["sha256"])
        self.assertEqual(identity["checkpoint_sha256"], self.record("20K-NEW GP3")["sha256"])

    def test_public_names_and_private_locations(self):
        self.assertIsNone(PRIVATE.search("ASMC 경진대회 · B-ASMC / 20K-NEW / CUM / GP-R3"))
        self.assertIsNone(PRIVATE.search("Starting model B-ASMC."))
        for location in ("/mnt/d/files", "/home/name", "https://example.org/ASMC",
                         "project-ASMC", "asmc-dev:gpu", r"C:\data\ASMC\weights"):
            self.assertIsNotNone(PRIVATE.search(location), location)
