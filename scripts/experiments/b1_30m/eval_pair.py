"""Final checkpoint evaluation only. Predictions are retained as lossless bit fields."""

import argparse
import csv
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from archive_input import check, read, sha
from build import write_json
from inputs import spec
from paired_inputs import BASE_ID, DATA_ID, PairedInputs
from pair_metrics import aggregate, background, balanced
from train_pair import OUT, STEPS, UPSTREAM
from twinlite_morai import (
    configure_twinlite_task,
    load_external_twinlite,
    task_from_checkpoint,
)

PROFILE = Path(__file__).resolve().parents[3] / "config/roi9_front_v1"
NAMES = ("B0", "B1-4C", "B1-5C")


def load_net(name):
    folder = Path("/b0") if name == "B0" else OUT / name
    ckpt = folder / "checkpoint.pt"
    receipt = read(folder / "complete.json")
    digest = sha(ckpt)
    check(
        receipt["sha256"] == digest
        and receipt["step"] == STEPS
        and receipt["name"] == name,
        "checkpoint",
    )
    check(
        digest == BASE_ID
        if name == "B0"
        else receipt["protocol"] == sha(OUT / "protocol.json"),
        "wrong run",
    )
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    check(
        state["step"] == STEPS and state["name"] == name and state["parent"] is None,
        "scratch initialization",
    )
    task = task_from_checkpoint(state)
    check(task == spec(5 if name in ("B1-5C", "B1-C5") else 4), "task identity")
    net, upstream = load_external_twinlite("medium")
    check(state["upstream_commit"] == upstream == UPSTREAM, "upstream drift")
    configure_twinlite_task(net, task)
    net.load_state_dict(state["model_state_dict"], strict=True)
    return net.eval().cuda(), digest


def regions():
    check(
        sha(PROFILE / "regions.png")
        == read(PROFILE / "profile.json")["regions_sha256"],
        "ROI",
    )
    roi = cv2.imread(str(PROFILE / "regions.png"), 0)[::2, ::2]
    check(roi.shape == (360, 640) and set(np.unique(roi)) == set(range(9)), "ROI shape")
    return torch.from_numpy(np.pad(roi, ((12, 12), (0, 0)), constant_values=255))


def count_batch(pred, drive, grid, roi, five):
    """White/yellow merged after argmax. Keep the drive head's own validity."""
    label = grid[:, 0]
    valid = grid[:, 2].bool()
    lane = (pred == 1) | (pred == 2)
    known = (label == 0) & grid[:, 1].bool()
    values = {}

    def count(key, mask):
        values[key] = mask.sum(dim=(1, 2))

    def binary(head, p, y, ok):
        count(head + "_tp", p & y & ok)
        count(head + "_fp", p & ~y & ok)
        count(head + "_fn", ~p & y & ok)

    binary("lane", lane, (label == 1) | (label == 2), valid)
    binary("stop", pred == 3, label == 3, valid)
    binary("drive", drive.bool(), grid[:, 3].bool(), grid[:, 4].bool())
    if five:
        binary("symbol", pred == 4, label == 4, valid)
    for zone, mask in (
        ("upper", roi < 4),
        ("hood", roi == 8),
        ("combined", (roi < 4) | (roi == 8)),
    ):
        bg = known & mask
        count(zone + "_bg", bg)
        count(zone + "_fp", bg & lane)
        count(zone + "_outside_fp", bg & lane & ~valid)
    matrix = torch.stack(list(values.values()), dim=1).cpu().tolist()
    return [dict(zip(values, row)) for row in matrix]


def save_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def legacy_check(role, report, rows, cells):
    root = Path("/old_metrics")
    if role == "fixed_test":
        prev = read(root / "test.json")
        old = {(r["road"], r["weather"], r["hour"]): r for r in prev["cell_stats"]}
        check(prev["checkpoint"] == BASE_ID and len(old) == 432, "legacy reference")
        deltas = [
            abs(r["iou"] - old[r["road"], r["weather"], r["hour"]]["iou"])
            for r in cells
        ]
        report["legacy"] = dict(
            mean432=prev["macro"],
            max_cell_abs_delta=max(deltas),
            changed_cells=sum(x != 0 for x in deltas),
        )
    else:
        prev = read(root / "daytime_validation.json")
        check(
            prev["checkpoint"] == BASE_ID
            and [r["id"] for r in prev["frames"]] == [r["id"] for r in rows],
            "validation reference",
        )
        report["legacy"] = dict(
            pooled=prev["pooled"], abs_delta=abs(report["lane"]["iou"] - prev["pooled"])
        )


@torch.inference_mode()
def evaluate(name, ds, model, digest, roi):
    five = name in ("B1-5C", "B1-C5")
    ds.classes = 5  # GT retains the symbol channel even for controls.
    dest = OUT / "scores" / name / ds.role
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    loader = DataLoader(
        ds,
        batch_size=8,
        shuffle=False,
        num_workers=1,
        multiprocessing_context="fork",
        pin_memory=True,
    )
    start = time.monotonic()
    saved = []
    for x, g in loader:
        x = x.cuda(non_blocking=True).permute(0, 3, 1, 2).float().mul_(1 / 255)
        g = g.cuda(non_blocking=True)
        d, m = model(x)
        p = m.argmax(1)
        drive = d.argmax(1)
        values = count_batch(p, drive, g, roi, five)
        for stats in values:
            r = ds.rows[len(rows)]
            rows.append(
                dict(
                    id=r["id"],
                    road=r["road"],
                    weather=r["weather"],
                    hour=int(r["hour"]),
                    **stats,
                )
            )
        saved.append((p | (drive << 3)).byte().cpu().numpy())
        if len(saved) == 16 or len(rows) == len(ds):
            data = np.concatenate(saved)
            np.savez_compressed(
                dest / f"{len(rows) - len(data):05}.npz", pred=data, checkpoint=digest
            )
            saved = []
    check(len(rows) == len(ds), "coverage")
    cells = []
    report = dict(
        name=name,
        role=ds.role,
        checkpoint=digest,
        data=DATA_ID,
        frames=len(rows),
        lane=aggregate(rows, "lane"),
        stop=aggregate(rows, "stop"),
        drive=aggregate(rows, "drive"),
        background=background(rows),
    )
    if five:
        report["symbol"] = aggregate(rows, "symbol")
    if ds.role == "fixed_test":
        report["lane_balanced"], cells = balanced(rows)
        save_rows(dest / "cells.csv", cells)
    if name == "B0":
        legacy_check(ds.role, report, rows, cells)
    check(
        report["stop"]["positive_frames"] == (153 if ds.role == "B0_validation" else 0),
        "stop support",
    )
    if five:
        check(
            report["symbol"]["positive_frames"]
            == (261 if ds.role == "B0_validation" else 1188),
            "symbol support",
        )
    save_rows(dest / "frames.csv", rows)
    report["frames_sha256"] = sha(dest / "frames.csv")
    report["seconds"] = time.monotonic() - start
    write_json(dest / "summary.json", report)
    print(
        name,
        ds.role,
        report["lane"]["iou"],
        report.get("lane_balanced", {}).get("mean18"),
        report.get("legacy"),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", choices=NAMES + ("B1-C5",))
    args = parser.parse_args()
    torch.set_num_threads(2)
    roi = regions().cuda()
    for role in ("B0_validation", "fixed_test"):
        ds = PairedInputs(role)
        for name in args.models:
            model, digest = load_net(name)
            evaluate(name, ds, model, digest, roi)
            del model


if __name__ == "__main__":
    main()
