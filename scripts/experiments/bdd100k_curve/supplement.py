"""Interpret scores with explicit differences between detectors and target definitions."""

import cv2
import numpy as np
from bddio import A, C, D, Pictures, V, check, read, readrows, roi, verify
from cases import FN, FP, TP, show
from metrics import load
from plots import AMBER, BLUE, GREY, INK, SUB, TEAL, axes, board, finish


def transfer():
    m = read(A / "transfer_summary.json")
    agg = readrows(A / "refit_aggregate.csv")
    data = [q for q in readrows(A / "transfer_methods.csv") if q["budget"] == "20"]
    f = board(
        "08    /    TRANSFER",
        "Reviewing predictions from the simulator model",
        "The detector stays fixed. The left panel uses the original review rules. The right panel refits only the IoU estimator.",
    )
    ax = axes(f, [0.157, 0.23, 0.309, 0.42])
    ax.set_title(
        "Major errors per 2,000 reviews", weight="bold", color=INK, pad=27, size=15
    )
    ax.grid(False)
    vals = [m["important"] * 0.2] + [
        int(next(r["hits"] for r in data if r["method"] == k))
        for k in ["Entropy", "GP22", "Gate"]
    ]
    for j, (v, c) in enumerate(zip(vals, [GREY, BLUE, AMBER, TEAL])):
        ax.barh(3 - j, v, color=c, height=0.58)
        ax.text(
            v - 35,
            3 - j,
            f"{v:,.1f}" if j == 0 else f"{v:,}",
            c="white",
            ha="right",
            va="center",
            weight="bold",
        )
    ax.set_yticks([3, 2, 1, 0], ["Random*", "Entropy", "GP22 IoU", "CURVE Gate"])
    ax.set_xlim(0, 2000)
    ax.set_xticks([0, 500, 1000, 1500, 2000])
    ax.set_xlabel("Frames meeting the spatial rule", labelpad=10)
    ax = axes(f, [0.57, 0.23, 0.359, 0.42])
    ax.set_title(
        "IoU estimation on the same predictions",
        weight="bold",
        pad=27,
        color=INK,
        size=15,
    )
    for field, col, name in [
        ("affine_mae", GREY, "Linear calibration"),
        ("mae", TEAL, "Refitted GP"),
    ]:
        x = np.asarray([float(r[field]) for r in agg])
        y = np.asarray([float(r[field + "_std"]) for r in agg])
        ax.errorbar(
            np.arange(6),
            x,
            yerr=y,
            marker="o",
            color=col,
            lw=2.5,
            label=name,
            capsize=4,
        )
        ax.annotate(
            f"{x[-1]:.4f}",
            (5, x[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=col,
            weight="bold",
        )
    ax.set_xticks(range(6), [f"{int(r['labels']):,}" for r in agg], size=11)
    ax.set_ylabel("MAE", labelpad=8)
    ax.set_ylim(0, 0.035)
    ax.set_xlim(-0.25, 6.15)
    ax.legend(loc="upper right", frameon=False, fontsize=12)
    ax.set_xlabel("BDD labels drawn per seed", labelpad=10)
    f.text(
        0.055,
        0.735,
        f"Without BDD fitting, the original GP22 MAE is {m['mae']:.4f}. The detector averages only {m['mean_iou']:.2%} IoU on real roads.",
        weight="bold",
        color=TEAL,
        fontsize=14,
    )
    finish(
        f,
        "simulator_transfer",
        "*Random is the expected count. Error bars show one standard deviation across three draws. Lower estimation error does not change the lane masks.",
    )


def detail():
    cases = readrows(V / "case_ids.csv")
    z = load("val", ("masks",))
    pictures = Pictures("val")
    with np.load(D / "val_labels.npz") as lab:
        gt = lab["lane"]
    regs = roi()
    border = cv2.morphologyEx(regs, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    f = board(
        "09    /    FRAME AUDIT",
        "How the review rule sees each frame",
        "The same nine regions are used on every camera. Thin white lines show region boundaries on the final panel.",
    )
    for j, t in enumerate(
        ["Camera", "Annotation", "Prediction", "Strict pixel errors"]
    ):
        f.text(0.233 + j * 0.18, 0.716, t, weight="bold", size=13)
    for i, rec in enumerate(cases):
        j = int(np.where(z["ids"] == rec["id"])[0][0])
        rgb = pictures[j][12:-12]
        a, b = [
            np.unpackbits(q[j]).reshape(360, 640).astype(bool) for q in [z["masks"], gt]
        ]
        img = show(rgb * 0.65, [(a & b, TP), (a & ~b, FP), (b & ~a, FN)])
        img[border] = 0.45 * img[border] + 0.55 * 255
        y = 0.552 - i * 0.151
        f.text(
            0.055,
            y + 0.108,
            rec["case"],
            weight="bold",
            color=TEAL if i < 2 else AMBER,
            size=14,
        )
        f.text(
            0.055, y + 0.076, rec["id"], family="DejaVu Sans Mono", color=SUB, size=10.5
        )
        f.text(
            0.055,
            y + 0.045,
            f"GP {float(rec['estimate']):.3f}   ·   IoU {float(rec['iou']):.3f}",
            size=11,
        )
        f.text(
            0.055, y + 0.015, f"Review rank {int(rec['rank_gp1400_s42']):,}", size=11
        )
        for c, item in enumerate(
            [rgb, show(rgb, [(b, TP)]), show(rgb, [(a, TP)]), img]
        ):
            ax = f.add_axes([0.22 + 0.18 * c, y, 0.167, 0.143])
            ax.imshow(item, interpolation="nearest")
            ax.axis("off")
    finish(
        f,
        "frame_audit",
        "IoU GP   /   2,000 of 10,000 frames selected.     Teal = overlap     Pink = extra prediction     Yellow = missed marking. The spatial rule allows a one-pixel shift.",
    )


def audit_draws():
    for group in ("bdd", "transfer"):
        q = readrows(A / (group + "_ledger.csv"))
        records = readrows(A / (group + "_random.csv"))
        check(len(records) == 3000, "random draws")
        for pct in (5, 10, 20):
            k = len(q) * pct // 100
            t = [v for v in records if int(v["budget"]) == pct]
            check(len(t) == 1000 and all(int(v["k"]) == k for v in t), "random budget")
            for v in readrows(A / (group + "_methods.csv")):
                name = v["method"]
                if int(v["budget"]) != pct or "rank_" + name not in q[0]:
                    continue
                chosen = [r for r in q if int(r["rank_" + name]) <= k]
                check(
                    len(chosen) == k
                    and int(v["hits"]) == sum(x["event"] == "True" for x in chosen)
                    and int(v["low_hits"]) == sum(x["low"] == "True" for x in chosen),
                    "ledger reconciliation",
                )
    print("Both ledgers matched across all 24 method-budget rows.")


if __name__ == "__main__":
    verify(C / "refit_evaluated.done")
    audit_draws()
    transfer()
    detail()
