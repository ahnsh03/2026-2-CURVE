"""Figures from captured RGB, frozen binary masks and measured tables. No model changes."""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from bddio import D, R, Pictures, check, readrows, rows, verify
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from medium_rank import ground, overlap
from review_acquisition import K
from review_guard import W
from review_inputs import load
from review_plan import Q
from review_transfer import Y

A = R / "24_report"
INK = "#152c3b"
SUB = "#43596a"
TEAL = "#006e65"
OCHRE = "#ad4919"
MUTED = "#6b8194"
GRID = "#dfe7eb"


def init():
    A.mkdir(exist_ok=True)
    if folder := os.environ.get("BDD_FONT_DIR"):
        for name in ("malgun.ttf", "malgunbd.ttf"):
            path = Path(folder) / name
            if path.is_file():
                font_manager.fontManager.addfont(str(path))
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next(
        (
            f
            for f in ("Malgun Gothic", "Noto Sans CJK KR", "NanumGothic")
            if f in available
        ),
        None,
    )
    check(family, "Install Korean fonts or set BDD_FONT_DIR")
    plt.rcParams.update(
        {
            "font.family": family,
            "axes.unicode_minus": False,
            "font.size": 11,
            "pdf.fonttype": 42,
            "text.color": INK,
            "axes.labelcolor": SUB,
            "xtick.color": SUB,
            "ytick.color": INK,
            "axes.edgecolor": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.grid": False,
            "axes.axisbelow": True,
            "figure.facecolor": "#ffffff",
            "savefig.facecolor": "#ffffff",
        }
    )


def title(fig, head, sub):
    fig.text(0.035, 0.945, head, fontsize=19, weight="bold", va="top")
    fig.text(0.036, 0.873, sub, fontsize=11.2, color=SUB, va="top")


def export(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(A / (name + "." + ext), dpi=175)
    plt.close(fig)


def examples(compact=False):
    verify(Q / "verify.done")
    verify(W / "eval.done")
    if compact:
        verify(A / "compact.done")
        z = load(R / "28_compact" / "public_full_42.npz")
        rank = z
        truth = load(R / "22_spatial" / "val.npz")
        meta = readrows(D / "val_meta.csv")
        t = {
            k: np.array([r[k] for r in meta]) for k in ("weather", "scene", "timeofday")
        }
        t["ids"] = truth["ids"]
        np.testing.assert_array_equal(t["ids"], [r["id"] for r in meta])
        t["t"] = np.column_stack([truth["public_" + key] for key in ("tp", "fp", "fn")])
        method, protected_name = "gp7_low", "gp7_low_mass90"
        label = "compact_examples"
    else:
        z = load(Q / "public_val_scores.npz")
        t = load(Q / "public_val_truth.npz")
        rank = load(W / "public_val_42.npz")
        method, protected_name = "gp18_event", "gp18_event_mass90"
        label = "examples"
    basefile = label
    np.testing.assert_array_equal(z["ids"], t["ids"])
    np.testing.assert_array_equal(z["ids"], rank["ids"])
    k = len(z["ids"]) // 5
    iou = overlap(t["t"])
    est = z["estimated" if compact else "gp11_42"]
    pred = t["t"][:, :2].sum(1) > 0
    low = iou < 0.25
    base = rank[method] <= k
    protected = rank[protected_name] <= k
    specs = [
        ("실측 IoU 0.40 이상", pred & (iou >= 0.4) & ~base & ~protected),
        ("낮은 IoU", pred & low & base & protected),
        ("차선 전체 미검출", ~pred & low & ~base & protected),
        ("두 마스크 모두 비어 있음", np.isnan(iou) & ~protected),
    ]
    picks = []
    for label, mask in specs:
        ix = np.flatnonzero(mask)
        check(len(ix) > 0, "no example")
        m = np.median(est[ix])
        i = ix[np.lexsort((z["ids"][ix], abs(est[ix] - m)))[0]]
        picks.append((label, i, len(ix)))
    samples = [i for _, i, _ in picks]
    chosen = z["ids"][samples]
    ds = Pictures("val")
    index = {v: i for i, v in enumerate(ds.ids)}
    reference = ground(chosen, "val")
    predicted = {}
    for f in verify(Q / "features" / "val.done")["sha256"]:
        batch = load(R / f)
        for j, id_ in enumerate(batch["ids"]):
            if id_ in chosen:
                predicted[id_] = batch["p_public"][j]
    fig = plt.figure(figsize=(13.5, 9.65))
    title(
        fig,
        "빈 예측만 보고 차선을 놓쳤는지 알 수 있을까?",
        f"BDD100K  ·  공개 Medium  ·  {len(iou):,}장 중 {k:,}장 검수  ·  GP 적합 시드 42",
    )
    left = [0.036, 0.269, 0.502, 0.746]
    for x, h in zip(
        left, ["실제 주행 사진", "차선 예측", "저자 배포 정답", "IoU와 검수 결정"]
    ):
        fig.text(x, 0.808, h, weight="bold", fontsize=12.5)
    records = []
    for j, (label, i, n) in enumerate(picks):
        ident = z["ids"][i]
        rgb = ds[index[ident]][12:-12]
        pred_mask, gt = [
            np.unpackbits(v).reshape(360, 640) for v in (predicted[ident], reference[j])
        ]
        tp = (pred_mask & gt).sum()
        np.testing.assert_array_equal(
            [tp, pred_mask.sum() - tp, gt.sum() - tp], t["t"][i]
        )
        center = 0.706 - 0.177 * j
        for x, im, color in zip(
            left, [rgb, pred_mask, gt], [None, "#64ebca", "#ffd88e"]
        ):
            ax = fig.add_axes((x, center - 0.085, 0.22, 0.17))
            ax.imshow(
                im,
                cmap=ListedColormap(["#101f2a", color]) if color else None,
                vmin=0,
                vmax=1,
                interpolation="nearest",
            )
            ax.set_axis_off()
            if color and not im.any():
                ax.text(
                    0.5,
                    0.5,
                    "0 pixels",
                    ha="center",
                    va="center",
                    color="#a0b2bf",
                    transform=ax.transAxes,
                    fontsize=11,
                )
        true = f"{iou[i]:.3f}" if np.isfinite(iou[i]) else "미정의"
        main = "검수" if base[i] else "제외"
        after = "검수" if protected[i] else "제외"
        fig.text(
            left[3],
            center + 0.049,
            label,
            weight="bold",
            fontsize=12.5,
            color=OCHRE if j == 2 else TEAL,
        )
        fig.text(
            left[3],
            center + 0.013,
            f"GP 추정 {est[i]:.3f}    실측 {true}",
            fontsize=10.5,
        )
        fig.text(
            left[3],
            center - 0.021,
            f"저품질 GP  {main}     보완 후  {after}",
            fontsize=10.5,
        )
        fig.text(
            left[3],
            center - 0.055,
            f"{ident}  /  {t['timeofday'][i]}",
            fontsize=9,
            color=SUB,
        )
        records.append(
            dict(
                label=label,
                eligible=n,
                id=ident,
                weather=t["weather"][i],
                time=t["timeofday"][i],
                scene=t["scene"][i],
                estimated_iou=est[i],
                iou=iou[i],
                tp=t["t"][i, 0],
                fp=t["t"][i, 1],
                fn=t["t"][i, 2],
                rank_method=method,
                review_rank=rank[method][i],
                protected_rank=rank[protected_name][i],
                budget=k,
            )
        )
    ds.fp.close()
    fig.text(
        0.036,
        0.045,
        "차선 출력 7개로 각각 IoU와 저품질 여부를 추정했다. 보완 방식은 빈 예측에서 차선 확률의 합을 확인했다."
        if compact
        else "추정값은 11열 GP, 검수 순위는 저품질 여부를 학습한 18열 GP로 계산했다. 빈 예측은 차선 확률의 합을 이용해 별도로 검토했다.",
        color=SUB,
        fontsize=10,
    )
    fig.text(
        0.036,
        0.020,
        "각 조건에서 추정 IoU가 중앙값에 가장 가까운 사진을 표시했다. 두 마스크가 모두 비면 IoU를 계산하지 않았다.",
        color=SUB,
        fontsize=10,
    )
    rows(A / (basefile + ".csv"), records)
    export(fig, basefile)


def barplot():
    data = {(r["case"], r["method"]): r for r in readrows(Q / "comparison.csv")}
    guard = {(r["case"], r["method"]): r for r in readrows(W / "comparison.csv")}
    fig = plt.figure(figsize=(13, 7))
    title(
        fig,
        "검수한 사진 중 실제로 차선 IoU가 낮았던 비율",
        "검수 예산 20%  ·  사진별 IoU 0.25 미만  ·  두 인지모델에서 선별 방법별로 검수량 고정",
    )
    labels = [
        "무작위 기대",
        "마스크 신뢰도",
        "IoU 추정 GP  ·  11열",
        "저품질 GP  ·  11열",
        "저품질 GP  ·  18열",
        "로지스틱 회귀  ·  18열",
    ]
    colors = [MUTED, INK, "#357195", "#488978", TEAL, "#6a6297"]
    keys = ["random", "confidence", "gp11", "gp11_event", "gp18_event", "logit18"]
    for j, (case, detector, evals) in enumerate(
        [
            ("public_val", "공개 Medium", "검증 8,000장 중 1,600장"),
            ("b0_fresh", "BDD-B0", "별도 평가 12,960장 중 2,592장"),
        ]
    ):
        ax = fig.add_axes([0.19 + 0.425 * j, 0.24, 0.365, 0.445])
        scores = [100 * float(data[case, key]["precision"]) for key in keys]
        ax.barh(range(len(keys)), scores, color=colors, height=0.59)
        ax.set_xlim(0, 111)
        ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_yticks(range(len(keys)), labels if not j else [""] * len(labels))
        ax.tick_params(axis="both", length=0, pad=8)
        ax.set_ylim(len(keys) - 0.5, -0.5)
        ax.text(0, 1.185, detector, transform=ax.transAxes, fontsize=14, weight="bold")
        ax.text(0, 1.085, evals, transform=ax.transAxes, fontsize=10.5, color=SUB)
        for i, v in enumerate(scores):
            ax.text(
                v + 1.5,
                i,
                f"{v:.2f}",
                va="center",
                fontsize=10.2,
                weight="bold" if i in (2, 4) else "normal",
            )
        rate = 100 * float(guard[case, "gp18_event"]["miss_recall"])
        ax.text(
            0,
            -0.27,
            f"18열 GP의 차선 전체 미검출 회수율   {rate:.1f}%",
            transform=ax.transAxes,
            color=OCHRE,
            weight="bold",
            fontsize=10.5,
        )
    fig.text(
        0.036,
        0.043,
        "각 보정용 묶음에서 1,400장씩 세 번 뽑아 평균했다. 두 패널은 평가 사진과 인지모델이 달라 검수 방법은 각 패널 안에서 비교한다.",
        fontsize=10,
        color=SUB,
    )
    export(fig, "review_precision")


def labels():
    source = readrows(Y / "summary.csv")
    results = {
        (int(r["target_labels"]), r["method"]): float(r["mean"])
        for r in source
        if r["detector"] == "public" and r["metric"] == "mae"
    }
    k = {
        (r["method"], r["metric"]): float(r["mean"])
        for r in readrows(K / "summary.csv")
        if r["detector"] == "public"
    }
    fig = plt.figure(figsize=(13, 6.9))
    title(
        fig,
        "추가로 라벨을 붙일 사진은 어떻게 고를까?",
        "공개 Medium을 고정했다. 동일한 BDD100K 검증 사진에서 보정용 묶음을 바꿔 100회, 각 3개 시드로 확인했다.",
    )
    ax = fig.add_axes([0.1, 0.26, 0.38, 0.405])
    ax2 = fig.add_axes([0.625, 0.26, 0.314, 0.405])
    ax.text(
        0,
        1.28,
        "대상 환경에 맞춘 IoU 보정",
        weight="bold",
        fontsize=13,
        transform=ax.transAxes,
    )
    ax.text(
        0,
        1.14,
        "기존 GP의 보정 전 MAE   %.4f" % results[0, "source"],
        transform=ax.transAxes,
        color=SUB,
        fontsize=10.5,
    )
    sizes = [50, 100, 250, 500, 1000, 1400]
    for method, label, color in [
        ("target_gp", "GP 재적합", TEAL),
        ("affine", "기울기·절편 보정", OCHRE),
        ("isotonic", "신뢰도 단조 보정", INK),
    ]:
        ax.plot(
            range(len(sizes)),
            [results[v, method] for v in sizes],
            lw=2.2,
            marker="o",
            ms=5,
            label=label,
            color=color,
        )
    ax.set_xticks(range(len(sizes)), sizes)
    ax.set_yticks([0.055, 0.058, 0.061, 0.064, 0.067])
    ax.grid(axis="y", color=GRID)
    ax.set_ylabel("사진별 IoU MAE")
    ax.set_xlabel("추가 라벨 수", labelpad=7)
    ax.tick_params(length=0, pad=6)
    ax.legend(
        bbox_to_anchor=(0.5, -0.28),
        loc="upper center",
        frameon=False,
        ncol=3,
        fontsize=9.5,
        handlelength=1.4,
        columnspacing=1.1,
    )
    ax2.text(
        0,
        1.28,
        "야간 사진 25장 중 추가로 확보한 수",
        weight="bold",
        fontsize=13,
        transform=ax2.transAxes,
    )
    ax2.text(
        0,
        1.14,
        "주간 225장과 야간 25장 중 50장 선택",
        transform=ax2.transAxes,
        color=SUB,
        fontsize=10.5,
    )
    cases = ["uniform", "low_iou", "dark", "top_variance", "greedy_variance"]
    means = [k[m, "n_night"] for m in cases]
    ax2.barh(range(5), means, color=[MUTED, INK, OCHRE, TEAL, "#518779"], height=0.58)
    ax2.set_yticks(
        range(5),
        ["무작위", "추정 IoU 하위", "밝기 하위", "GP 분산 상위", "분산 순차 갱신"],
        fontsize=10,
    )
    for i, v in enumerate(means):
        ax2.text(v + 0.4, i, f"{v:.1f}", va="center", fontsize=10)
    ax2.set_xlim(0, 28)
    ax2.set_ylim(4.6, -0.6)
    ax2.set_xticks([0, 5, 10, 15, 20, 25])
    ax2.grid(axis="x", color=GRID)
    ax2.tick_params(length=0, pad=6)
    ax2.set_xlabel("확보한 야간 사진 수", labelpad=7)
    fig.text(
        0.036,
        0.035,
        "왼쪽은 보정용 라벨 수 실험이다. 오른쪽은 주간 650장으로 시작한 별도 실험이며, 시간대는 후보 구성과 사후 집계에만 사용했다.",
        color=SUB,
        fontsize=10,
    )
    export(fig, "calibration")


def full_summary():
    verify(A / "compact.done")
    d = {
        r["method"]: r
        for r in readrows(R / "28_compact" / "primary.csv")
        if r["case"] == "public_full"
    }
    t = {
        r["method"]: r
        for r in readrows(R / "26_source" / "primary.csv")
        if r["detector"] == "public"
    }
    vals = [
        t["random"],
        d["confidence"],
        t["gp11"],
        d["logit7_low"],
        d["gp7_low"],
        d["gp7_low_mass90"],
    ]
    method_names = [
        "무작위 기대",
        "마스크 신뢰도",
        "기존 IoU GP  ·  11개",
        "로지스틱 회귀  ·  7개",
        "저품질 GP  ·  7개",
        "저품질 GP  +  빈 예측 보완",
    ]
    fig = plt.figure(figsize=(13.5, 7.9))
    title(
        fig,
        "2,000장씩 검수했을 때 오류를 얼마나 찾았나?",
        "BDD100K 검증 10,000장  ·  공개 TwinLiteNet+ Medium  ·  train에서 1,400장으로 적합  ·  세 시드 평균",
    )
    n = float(vals[0]["low"])
    miss = int(float(vals[0]["miss"]))
    for j, x in enumerate((0.207, 0.662)):
        ax = fig.add_axes([x, 0.268, 0.311, 0.407])
        heads = ["저품질 사진 발견 수", "차선 전체 미검출 회수율"]
        note = [
            f"실제 IoU가 0.25 미만인 {n:,.0f}장 중",
            f"정답은 있지만 예측이 빈 {miss}장 중",
        ]
        ax.text(0, 1.248, heads[j], weight="bold", fontsize=14, transform=ax.transAxes)
        ax.text(0, 1.128, note[j], color=SUB, fontsize=11, transform=ax.transAxes)
        colors = [MUTED, INK, "#37668f", "#726392", TEAL, OCHRE]
        bars = [
            float(t["hits"])
            if j == 0
            else 100 * float(t.get("full_recall", t.get("miss_recall")))
            for t in vals
        ]
        ax.barh(range(6), bars, height=0.57, color=colors)
        ax.set_ylim(5.52, -0.52)
        ax.set_xlim(0, 1920 if j == 0 else 119)
        ax.set_xticks([0, 500, 1000, 1500] if not j else [0, 25, 50, 75, 100])
        ax.set_yticks(range(6), method_names if not j else [""] * 6, fontsize=10.5)
        ax.tick_params(axis="both", length=0, pad=7)
        ax.grid(axis="x", color=GRID)
        for i, b in enumerate(bars):
            num = f"{b:,.0f}장" if not j else f"{b:.1f}%"
            ax.text(
                b + (27 if not j else 1.8),
                i,
                num,
                va="center",
                fontsize=10.5,
                color=colors[i],
                weight="bold",
            )
    fig.text(
        0.036,
        0.14,
        "7개 특징은 차선 예측과 픽셀별 차선 확률에서 계산했다. 저품질 GP는 IoU가 기준을 밑도는 사진을 우선 검수한다.",
        color=SUB,
        fontsize=10.5,
    )
    fig.text(
        0.036,
        0.092,
        "빈 예측 보완은 차선 확률의 합이 충분히 큰 사진을 먼저 확인한다. 검수량을 유지하면서 완전 미검출을 더 많이 회수한다.",
        color=SUB,
        fontsize=10.5,
    )
    fig.text(
        0.036,
        0.036,
        "공개 검증 자료를 다시 이용한 탐색 결과다. 정답과 예측이 모두 비면 저품질 적중으로 세지 않았다.",
        color=SUB,
        fontsize=9.7,
    )
    export(fig, "full_summary")


if __name__ == "__main__":
    init()
    examples()
    examples(True)
    full_summary()
    barplot()
    labels()
