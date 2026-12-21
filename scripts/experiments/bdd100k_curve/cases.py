"""Illustrative post-hoc scenes. Their identity and counts are published in a sidecar."""

import numpy as np
from bddio import A, C, D, Pictures, V, check, readrows, rows, verify
from metrics import load
from plots import AMBER, SUB, TEAL, board, finish

TP = np.array([25, 241, 200])
FP = np.array([255, 78, 106])
FN = np.array([255, 207, 56])


def show(rgb, bands):
    b = rgb.copy().astype(float)
    for mask, color in bands:
        b[mask] = 0.12 * b[mask] + 0.88 * color
    return b.astype(np.uint8)


def choose(data):
    # Use a deterministic medoid in (IoU, estimated IoU), conditional on a
    # visible amount of GT and the indicated success or failure category.
    n = len(data)
    picked = []
    for name, chosen, fail in [
        ("Found error", 1, 1),
        ("Correctly skipped", 0, 0),
        ("False alarm", 1, 0),
        ("Missed error", 0, 1),
    ]:
        ids = [
            i
            for i, r in enumerate(data)
            if (int(r["rank_gp1400_s42"]) <= n // 5) == chosen
            and (r["event"] == "True") == fail
            and np.isfinite(float(r["iou"]))
        ]
        if not ids:
            continue
        easy = [
            i
            for i in ids
            if int(data[i]["gt"]) >= 500
            and int(data[i]["pred"]) >= 300
            and data[i]["timeofday"] != "unknown"
        ]
        if easy:
            ids = easy
        if name == "Correctly skipped":
            adverse = [
                i
                for i in ids
                if data[i]["weather"] in ["rainy", "snowy", "foggy"]
                or data[i]["timeofday"] == "night"
            ]
            if adverse:
                ids = adverse
        v = np.array([[float(data[i][k]) for k in ("iou", "estimate")] for i in ids])
        j = int(np.argmin(np.linalg.norm(v - np.median(v, axis=0), axis=1)))
        picked.append((name, ids[j]))
    return picked


def draw():
    verify(C / "bdd_evaluated.done")
    table = readrows(A / "bdd_ledger.csv")
    pictures = Pictures("val")
    pred = load("val", ("masks",))["masks"]
    with np.load(D / "val_labels.npz") as labels:
        gt = labels["lane"]
    selected = choose(table)
    rows(V / "case_ids.csv", (dict(case=k, **table[i]) for k, i in selected))
    panels = []
    for kind, i in selected:
        rec = table[i]
        check(pictures.ids[i] == rec["id"], "wrong photograph")
        rgb = pictures[i][12:-12]
        y, p = [np.unpackbits(m[i]).reshape(360, 640).astype(bool) for m in [gt, pred]]
        check(int(rec["tp"]) == (y & p).sum(), "pixel mismatch")
        error = show(rgb * 0.65, [(y & p, TP), (~y & p, FP), (y & ~p, FN)])
        panels.append(
            (kind, rec, rgb, show(rgb, [(y, TP)]), show(rgb, [(p, TP)]), error)
        )
    f = board(
        "06    /    PERCEPTION",
        "Lane masks on real roads",
        "Each row compares the same camera frame, its binary annotation, the model output and pixel-level errors.",
    )
    for j, t in enumerate(
        ["Camera RGB", "Lane annotation", "Lane prediction", "Pixel comparison"]
    ):
        f.text(0.061 + j * 0.23, 0.726, t, size=14, weight="bold")
    for j, (kind, rec, *images) in enumerate(panels[:3]):
        for k, img in enumerate(images):
            ax = f.add_axes(
                [
                    0.061 + 0.23 * k,
                    0.504 - 0.202 * j,
                    0.193,
                    0.193,
                ]
            )
            ax.imshow(img, interpolation="nearest")
            ax.axis("off")
        f.text(
            0.068,
            0.518 - 0.202 * j,
            " " + rec["timeofday"].title() + "  /  " + rec["weather"].title() + " ",
            color="white",
            fontsize=10,
            bbox=dict(
                boxstyle="square,pad=.24",
                facecolor="#0F2632",
                alpha=0.90,
                edgecolor="none",
            ),
        )
        f.text(
            0.758,
            0.518 - 0.202 * j,
            f" IoU {float(rec['iou']):.3f} ",
            color="white",
            fontsize=10,
            bbox=dict(
                boxstyle="square,pad=.24",
                facecolor="#0F2632",
                alpha=0.90,
                edgecolor="none",
            ),
        )
    finish(
        f,
        "lane_detection",
        "Illustrative validation images   /   Pixel comparison uses strict overlap.        Teal = overlap        Pink = extra prediction        Yellow = missed marking",
    )
    f = board(
        "07    /    REVIEW DECISIONS",
        "What gets sent for review?",
        "The IoU GP ranks frames by estimated quality. A separate spatial rule checks whether each frame contains a major error.",
    )
    for j, (kind, rec, rgb, _, __, err) in enumerate(panels):
        left = 0.055 + (j % 2) * 0.46
        bottom = 0.442 - (j // 2) * 0.327
        f.text(
            left,
            bottom + 0.25,
            kind,
            weight="bold",
            size=16,
            color=TEAL if j < 2 else AMBER,
        )
        f.text(
            left + 0.417,
            bottom + 0.25,
            rec["timeofday"].title() + "  /  " + rec["weather"].title(),
            ha="right",
            size=11,
            color=SUB,
        )
        for k, img in enumerate([rgb, err]):
            ax = f.add_axes([left + k * 0.211, bottom + 0.026, 0.207, 0.207])
            ax.imshow(img, interpolation="nearest")
            ax.axis("off")
        f.text(
            left,
            bottom - 0.004,
            f"GP estimate {float(rec['estimate']):.3f}     Measured IoU {float(rec['iou']):.3f}     Rank {int(rec['rank_gp1400_s42']):,}",
            size=11,
        )
    finish(
        f,
        "real_world_cases",
        "Camera and strict pixel comparison   /   Teal = overlap      Pink = extra prediction      Yellow = missed marking. The review error rule allows a one-pixel shift.",
    )


if __name__ == "__main__":
    draw()
