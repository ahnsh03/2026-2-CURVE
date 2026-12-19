"""Single evaluation of each independent holdout, comparison with r4 and local plots."""

import csv
import json

import cv2
import numpy as np
import torch

from prepare import PARENT, PARENT_SHA, WEATHER, check, digest
from run import ROOT, ROAD_MARKING_TASK, build, configure_twinlite_task, load_external_twinlite
from scratch_eval import PERIODS, benchmark, evaluate
from scratch_plan import EPOCHS, STEPS, TEST, TOTAL

COLORS = np.array([[0, 0, 0], [255, 255, 255], [255, 216, 0], [241, 68, 78], [0, 224, 197]], np.uint8)


def save_examples(folder, ds, examples):
    result = {}
    for tag, (score, i, code) in examples.items():
        rgb = ds[i][0].numpy()[:691200].reshape(360, 640, 3)
        panels = []
        for label, mask in [("RGB", None), ("Ground truth", code // 5), ("Prediction", code % 5)]:
            panel = rgb.copy()
            if mask is not None:
                take = mask > 0
                panel[take] = COLORS[mask[take]]
            panel = cv2.copyMakeBorder(panel, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(21, 30, 48))
            cv2.putText(
                panel, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA
            )
            panels.append(panel)
        name = ds.role + "-" + tag + ".png"
        check(cv2.imwrite(str(folder / name), np.hstack(panels)[:, :, ::-1]), name)
        result[tag] = dict(index=i, score=score, file=name)
    return result


def test(folder, meta, frames, batches):
    complete = json.loads((folder / "complete.json").read_text())
    sha = digest(folder / "best.pt")
    check(complete["steps"] == TOTAL and complete["sha256"] == sha, "training incomplete")
    state = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    check(state["config"] == meta and complete["best_epoch"] == state["epoch"], "wrong best")
    net = build("scratch")[0]
    net.load_state_dict(state["model_state_dict"])
    net.cuda().to(memory_format=torch.channels_last)
    base, _ = load_external_twinlite("medium")
    configure_twinlite_task(base, ROAD_MARKING_TASK)
    weight = ROOT / "models/perception" / PARENT / "checkpoint.pt"
    check(digest(weight) == PARENT_SHA, "incorrect baseline")
    base.load_state_dict(torch.load(weight, weights_only=True, map_location="cpu")["model_state_dict"])
    base.cuda().to(memory_format=torch.channels_last)
    for role in TEST:
        path = folder / (role.replace("_", "-") + ".json")
        if path.exists():
            previous = json.loads(path.read_text())
            check(
                previous["best_sha"] == sha and previous["baseline_sha"] == PARENT_SHA,
                "holdout already evaluated",
            )
            continue
        ds = frames(role)
        examples = {}
        result = evaluate(net, batches(ds), examples)
        baseline = evaluate(base, batches(ds), legacy=True)
        result.update(
            best_sha=sha,
            baseline_sha=PARENT_SHA,
            baseline=baseline,
            examples=save_examples(folder, ds, examples),
        )
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
        tmp.replace(path)
        print("TEST", role, result["pooled"], baseline, flush=True)
    speed = folder / "latency.json"
    if not speed.exists():
        speed.write_text(json.dumps(dict(scratch=benchmark(net), r4=benchmark(base)), indent=2))


def report(folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dev = [
        json.loads((folder / f"dev-{e:02d}.json").read_text())["dev_road"] for e in range(1, EPOCHS + 1)
    ]
    complete = json.loads((folder / "complete.json").read_text())
    with (folder / "train_metrics.csv").open() as f:
        steps = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    axes[0].plot(
        [int(r["step"]) / STEPS for r in steps], [float(r["loss"]) for r in steps], color="#006d77"
    )
    axes[0].set(title="Training loss", xlabel="Epoch")
    epochs = range(1, EPOCHS + 1)
    for name in ("background", "white_lane", "yellow_lane", "stopline", "road_sign", "drivable"):
        axes[1].plot(epochs, [r["pooled"][name + "_iou"] for r in dev], label=name)
    axes[1].plot(epochs, [r["macro_sign_iou"] for r in dev], "k--", label="sign, 18 groups")
    axes[1].axvline(complete["best_epoch"], alpha=0.4, color="gray")
    axes[1].set(title="Road validation IoU", xlabel="Epoch", ylim=(0, 1))
    axes[1].legend(fontsize=8, ncol=2)
    fig.savefig(folder / "curves.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    rows = []
    for ax, role in zip(axes, TEST):
        r = json.loads((folder / (role.replace("_", "-") + ".json")).read_text())
        m = np.array(
            [
                [(r["environment"][w + "_" + p] or {}).get("road_sign_iou") for p in PERIODS]
                for w in WEATHER
            ],
            dtype=float,
        )
        im = ax.imshow(m, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        for (i, j), v in np.ndenumerate(m):
            ax.text(
                j,
                i,
                "N/A" if np.isnan(v) else f"{v:.3f}",
                ha="center",
                va="center",
                color="white" if v < 0.55 else "black",
            )
        ax.set_xticks(range(3), PERIODS)
        ax.set_yticks(range(6), WEATHER)
        ax.set_title(role + " | sign IoU")
        for name, v in [("overall", r["pooled"]), ("r4", r["baseline"]), *r["area"].items()]:
            if v:
                rows.append(dict(split=role, group=name, **v))
    fig.colorbar(im, ax=axes)
    fig.savefig(folder / "environment.png", dpi=160)
    plt.close(fig)
    with (folder / "comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("REPORT COMPLETE", flush=True)
