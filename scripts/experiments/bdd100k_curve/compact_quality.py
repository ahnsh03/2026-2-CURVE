"""Display existing GP and monotone confidence predictions on exactly the same 8k photos."""

import time

import numpy as np
from matplotlib.colors import LogNorm
from scipy.stats import spearmanr

from bddio import check, readrows, rows, seal, verify
from medium_plan import U
from review_compact import DEST
from review_inputs import load
from review_plan import SEEDS
from review_spatial import L
from review_visuals import A, INK, SUB, export, init, plt
from role_eval import average
from source_protocol import SRC


def scores(y, mu):
    ok = np.isfinite(y)
    x = y[ok]
    m = mu[ok]
    check(len(x) > 0 and np.all((m >= 0) & (m <= 1)), "invalid estimates")
    err = abs(m - x)
    return dict(
        defined=len(x),
        mae=err.mean(),
        bias=(m - x).mean(),
        median=np.median(err),
        p90=np.quantile(err, 0.9),
        within_005=(err <= 0.05).mean(),
        within_010=(err <= 0.10).mean(),
        spearman=spearmanr(m, x).statistic,
    )


def summarize():
    marker = A / "numeric.done"
    if marker.exists():
        verify(marker)
        return
    deps = [
        A / "matched.done",
        U / "verify.done",
        DEST / "summary.done",
        L / "val.done",
    ]
    for f in deps:
        verify(f)
    truth = load(L / "val.npz")
    train = load(SRC / "source.npz")
    matched = {
        (r["detector"], r["fit"]): r
        for r in readrows(A / "matched_8k.csv")
        if r["method"] == "iou_gp7"
    }
    results = []
    rows_out = []
    for det in ("public", "b0"):
        test_ids = load(DEST / f"{det}_val_42.npz")["ids"]
        val_rows = {v: i for i, v in enumerate(truth["ids"])}
        ev = np.array([val_rows[v] for v in test_ids])
        check(len(test_ids) == len(set(test_ids)) == 8000, "wrong sample")
        y = truth[det + "_iou"][ev]
        for fitname, panel, source, d in [
            ("train", "full", train, "train_8k"),
            ("cal", "val", truth, "cal_8k"),
        ]:
            earlier = load(U / f"{fitname}_{det}_scores.npz")
            source_y = dict(zip(source["ids"], source[det + "_iou"]))
            loc = {k: i for i, k in enumerate(earlier["ids"])}
            ix = np.array([loc[k] for k in test_ids])
            for s in SEEDS:
                policy = load(DEST / f"{det}_{panel}_{s}.npz")
                model = load(U / f"{fitname}_{det}_{s}.npz")
                np.testing.assert_array_equal(earlier["ids"], policy["ids"])
                check(set(test_ids).isdisjoint(policy["fit"]), "leakage")
                used = [v for v in policy["fit"] if np.isfinite(source_y[v])]
                np.testing.assert_array_equal(model["ids"], used)
                np.testing.assert_allclose(
                    model["y"], [source_y[v] for v in used], atol=1.0e-12, rtol=0
                )
                predictions = dict(
                    isotonic=earlier[f"isotonic_{s}"][ix],
                    gp11=earlier[f"gp_{s}"][ix],
                    gp7=policy["estimated"][ix],
                )
                for method, mu in predictions.items():
                    results.append(
                        dict(
                            detector=det,
                            fit=d,
                            method=method,
                            seed=s,
                            fit_used=len(used),
                            **scores(y, mu),
                        )
                    )
                for i, id_ in enumerate(test_ids):
                    rows_out.append(
                        dict(
                            detector=det,
                            fit=d,
                            seed=s,
                            id=id_,
                            iou=y[i] if np.isfinite(y[i]) else "",
                            **{k: a[i] for k, a in predictions.items()},
                        )
                    )
    out = list(average(results, ("detector", "fit", "method")))
    for r in out:
        if r["method"] == "gp7":
            source = matched[(r["detector"], r["fit"])]
            for k in ("defined", "mae", "bias", "within_010"):
                np.testing.assert_allclose(r[k], float(source[k]), rtol=0, atol=1.0e-12)
    table = []
    for file, data in [
        ("numeric", out),
        ("numeric_seeds", results),
        ("numeric_photos", rows_out),
    ]:
        path = A / f"{file}.csv"
        rows(path, data)
        table.append(path)
    seal(marker, [*table, *deps], unix=time.time(), fit_checks=12, rows=len(rows_out))


def support():
    marker = A / "label_support.done"
    if marker.exists():
        verify(marker)
        return
    records = []
    paths = [SRC / "source.npz", L / "val.npz"]
    for split, path in zip(("gp", "val"), paths):
        z = load(path)
        for det in ("public", "b0"):
            y = z[det + "_iou"]
            gt = z[det + "_gt"]
            pred = z[det + "_pred"]
            both = (gt == 0) & (pred == 0)
            np.testing.assert_array_equal(np.isnan(y), both)
            records.append(
                dict(
                    split=split,
                    detector=det,
                    n=len(y),
                    both_empty=both.sum(),
                    gt_median=np.median(gt),
                    pred_median=np.median(pred),
                    gt_q25=np.quantile(gt, 0.25),
                    gt_q75=np.quantile(gt, 0.75),
                    mean_defined_iou=np.nanmean(y),
                    low=(y < 0.25).sum(),
                    gt_pixels=int(gt.sum()),
                    prediction_pixels=int(pred.sum()),
                )
            )
    table = A / "label_support.csv"
    rows(table, records)
    seal(marker, [table, *paths], unix=time.time())


def diagram():
    init()
    metadata = {
        (r["detector"], r["fit"], r["method"]): r for r in readrows(A / "numeric.csv")
    }
    raw = [
        r
        for r in readrows(A / "numeric_photos.csv")
        if r["detector"] == "public" and r["iou"]
    ]
    fig = plt.figure(figsize=(12.4, 6.9))
    fig.text(
        0.042,
        0.94,
        "적합에 쓴 사진이 달라지면 추정값도 달라진다",
        color=INK,
        weight="bold",
        fontsize=18,
        va="top",
    )
    fig.text(
        0.043,
        0.86,
        "공개 Medium  ·  동일한 8,000장 중 IoU가 정의된 7,658장  ·  7열 IoU GP  ·  적합 시드 3개",
        fontsize=11,
        color=SUB,
    )
    hist = []
    for name in ("train_8k", "cal_8k"):
        pairs = np.array(
            [(float(r["iou"]), float(r["gp7"])) for r in raw if r["fit"] == name]
        )
        h, _, _ = np.histogram2d(
            pairs[:, 0], pairs[:, 1], bins=50, range=((0, 1), (0, 1))
        )
        check(h.sum() == 3 * 7658, "lost measurements")
        hist.append(h)
    scale = LogNorm(vmin=1, vmax=max(v.max() for v in hist))
    for j, (name, label) in enumerate(
        [
            ("train_8k", "학습 분할에서 1,400장"),
            ("cal_8k", "검증 분할에서 따로 둔 1,400장"),
        ]
    ):
        r = metadata["public", name, "gp7"]
        ax = fig.add_axes([0.088 + 0.416 * j, 0.193, 0.34, 0.54])
        ax.set_facecolor("#f1f5f6")
        heat = ax.imshow(
            np.ma.masked_equal(hist[j].T, 0),
            interpolation="nearest",
            origin="lower",
            extent=(0, 1, 0, 1),
            norm=scale,
            cmap="viridis",
        )
        ax.plot([0, 1], [0, 1], ls="--", lw=1.35, color="#b94722")
        ax.text(
            0,
            1.145,
            label,
            weight="bold",
            fontsize=12.8,
            transform=ax.transAxes,
            color=INK,
        )
        ax.text(
            0,
            1.052,
            f"MAE {float(r['mae']):.4f}    ·    평균 편향 {float(r['bias']):+.4f}",
            fontsize=10.5,
            transform=ax.transAxes,
            color=SUB,
        )
        ax.set_xlabel("실측 차선 IoU", labelpad=4)
        if j == 0:
            ax.set_ylabel("GP 추정 IoU", labelpad=6)
        ax.tick_params(length=0, pad=5)
    colorbar = fig.colorbar(heat, cax=fig.add_axes([0.889, 0.193, 0.014, 0.54]))
    colorbar.set_label("관측 수  ·  로그 눈금", fontsize=10.5, labelpad=8)
    fig.text(
        0.043,
        0.026,
        "점선은 실측값과 추정값이 일치하는 위치다. 사진마다 시드별 추정값 3개를 모두 표시했고, 색의 범위는 두 그림에 동일하게 적용했다.",
        color=SUB,
        fontsize=10,
    )
    export(fig, "numeric_iou")


if __name__ == "__main__":
    summarize()
    support()
    diagram()
