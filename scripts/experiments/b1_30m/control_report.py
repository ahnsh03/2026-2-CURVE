"""Collect only sealed, same-frame comparisons. Raw frame IDs and arrays stay local."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from archive_input import check, read, sha
from build import write_json
from pair_metrics import aggregate, background, balanced
from pair_report import NAMES, SPLITS, save

MODEL = "B1-C5"


def verified(root, model, role, reference):
    base = root / "scores" / model / role
    report = read(base / "summary.json")
    check(
        report["name"] == model
        and report["frames"] == SPLITS[role]
        and report["frames_sha256"] == sha(base / "frames.csv"),
        role,
    )
    with (base / "frames.csv").open() as stream:
        rows = [
            {k: v if k in ("id", "road", "weather") else int(v) for k, v in row.items()}
            for row in csv.DictReader(stream)
        ]
    ids = [r["id"] for r in rows]
    check(
        len(set(ids)) == len(ids) == SPLITS[role]
        and ids == reference.setdefault(role, ids),
        role,
    )
    for h in ("lane", "stop", "symbol", "drive"):
        if h in report:
            check(report[h] == aggregate(rows, h), h)
    if role == "fixed_test":
        check(
            report["lane_balanced"] == balanced(rows)[0]
            and report["background"] == background(rows),
            "fixed test",
        )
    return report, rows


def export(root, work, previous):
    audit = read(work / "training_audit.json")
    receipt = read(root / MODEL / "complete.json")
    check(
        receipt["sha256"] == sha(root / MODEL / "checkpoint.pt")
        and receipt["protocol"] == sha(root / "protocol.json") == audit["protocol"]
        and receipt["step"] == 10000,
        "receipt",
    )
    steps = [
        json.loads(line)
        for line in (root / MODEL / "steps.jsonl").read_text().splitlines()
    ]
    check(
        steps[-1]["step"] == 10000 and np.isfinite([r["loss"] for r in steps]).all(),
        "training",
    )
    gp = read(root / "gp22/summary.json")
    check(
        gp["checkpoint"] == receipt["sha256"]
        and gp["gp_sha256"] == sha(root / "gp22/joint_gp.npz"),
        "GP identity",
    )
    for name, digest in gp["inputs"].items():
        check(sha(root / "gp22" / (name + ".npz")) == digest, "GP data")
    gpdir = root / "gp22"
    used = set()
    for split, n in [("GP_fit", 1912), ("GP_cal", 1000), ("fixed_test", 2160)]:
        with np.load(gpdir / (split + ".npz"), allow_pickle=False) as z:
            ids = set(z["ids"])
            check(
                z["x"].shape == (n, 22)
                and z["y"].shape == (n, 4)
                and len(ids) == n
                and ids.isdisjoint(used)
                and np.isfinite(z["x"]).all()
                and z["columns"].tolist() == gp["columns"]
                and str(z["checkpoint"]) == gp["checkpoint"],
                split,
            )
            used.update(ids)
            if split == "fixed_test":
                y = z["y"][:, 0]
                valid = np.isfinite(y)
                pred = z["mean"][:, 0].clip(0, 1)
                hit = (z["lower"] <= y) & (z["upper"] >= y)
                np.testing.assert_allclose(
                    [np.mean(np.abs(pred[valid] - y[valid])), np.mean(hit[valid])],
                    [gp["fixed"]["mae"], gp["fixed"]["coverage90"]],
                    rtol=0,
                    atol=1e-12,
                )
    refs = {}
    summary = []
    types = []
    env = {}
    daytime = []
    roads = []
    for model in (*NAMES, MODEL):
        folder = root if model == MODEL else previous
        values, frames = {}, {}
        for s in SPLITS:
            values[s], frames[s] = verified(folder, model, s, refs)
        fixed = values["fixed_test"]
        val = values["B0_validation"]
        diag = values["road_diagnostic"]
        b = fixed["lane_balanced"]
        check(len({r["checkpoint"] for r in values.values()}) == 1, model)
        check(
            fixed["stop"]["positive_frames"] == 0
            and val["stop"]["positive_frames"] == 153
            and diag["stop"]["positive_frames"] == 249,
            "denominators",
        )
        if model == MODEL:
            check(fixed["checkpoint"] == receipt["sha256"], model)
        env[model] = b["environment"]

        road_rows = frames["road_diagnostic"]
        for road, counts in diag["by_road"].items():
            records = [r for r in road_rows if r["road"] == road]
            check(aggregate(records, "stop") == counts, "road counts")
            roads.append(dict(model=model, road=road, n=len(records), **counts))
        vrows = frames["B0_validation"]
        _, cells = balanced(frames["fixed_test"])
        means = []
        for w in ("Sunny", "Foggy"):
            for h in (11, 13, 15):
                v = [r for r in vrows if r["weather"] == w and r["hour"] == h]
                scores = [
                    r["iou"] for r in cells if r["weather"] == w and r["hour"] == h
                ]
                check(len(scores) == 3 and v, "daylight cells")
                means.append(float(np.mean(scores)))
                stop = aggregate(v, "stop")
                daytime.append(
                    {
                        "model": model,
                        "weather": w,
                        "hour": h,
                        "validation_n": len(v),
                        "validation_lane": aggregate(v, "lane")["iou"],
                        "stop_n": stop["positive_frames"],
                        "validation_stop": stop["iou"],
                        "validation_symbol": aggregate(v, "symbol")["iou"]
                        if "symbol" in val
                        else None,
                        "fixed_n": 15,
                        "fixed_lane": means[-1],
                    }
                )
        summary.append(
            dict(
                model=model,
                matched6=float(np.mean(means)),
                mean18=b["mean18"],
                worst4=b["worst4"],
                **b["daypart"],
                stop_validation=val["stop"]["iou"],
                stop_diagnostic=diag["stop"]["iou"],
                symbol_fixed=fixed.get("symbol", {}).get("iou"),
                upper_hood_ge100=fixed["background"]["combined"]["frames_ge100"],
                stop_false_frames=fixed["stop"]["false_alarm_frames"],
                stop_false_pixels=fixed["stop"]["fp"],
                drive_fixed=fixed["drive"]["iou"],
                checkpoint=fixed["checkpoint"],
            )
        )
        for split, result in values.items():
            for head in ["lane", "drive", "stop", "symbol"]:
                if head in result:
                    types.append(
                        dict(split=split, model=model, head=head, **result[head])
                    )
    save(work / "diagnostic_roads.csv", roads)
    save(work / "daylight.csv", daytime)
    save(work / "comparison.csv", summary)
    save(work / "class_counts.csv", types)
    per_env = []
    for k in sorted(env[MODEL]):
        w, phase = k.split("_")
        scores = {name: v[k] for name, v in env.items()}
        per_env.append(
            dict(
                weather=w,
                daypart=phase,
                **scores,
                delta_vs_B0_pp=100 * (scores[MODEL] - scores["B0"]),
                delta_vs_prior5_pp=100 * (scores[MODEL] - scores["B1-5C"]),
                **gp["environment"][k],
            )
        )
    save(work / "environments.csv", per_env)
    check(
        sum(read(work / "verified_maps.json")["verified"].values()) == 2628,
        "prediction audit",
    )
    write_json(
        work / "results.json",
        {
            "training": receipt,
            "models": summary,
            "quality": gp,
            "wins_vs_B0": sum(r["delta_vs_B0_pp"] > 0 for r in per_env),
            "wins_vs_prior5": sum(r["delta_vs_prior5_pp"] > 0 for r in per_env),
        },
    )
    print(summary[-1], gp["fixed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("root", "work", "previous"):
        parser.add_argument(arg, type=Path)
    export(**vars(parser.parse_args()))
