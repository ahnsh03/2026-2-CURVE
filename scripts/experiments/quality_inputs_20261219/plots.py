"""Render the locked primary comparison, the budget curve and one-block changes."""

import argparse
import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

INK = "#172D43"
MUTED = "#627284"
LINE = "#DAE3EC"
GOOD = "#007868"
LOSS = "#AF4931"
COLORS = {
    "old28": "#7B8697",
    "base25": "#325AAB",
    "single": GOOD,
    "drop_P": "#249281",
    "with_NF": "#346671",
    "append": "#97693D",
    "soft_rgb": "#8656A7",
    "drop_LR": "#2787AB",
}
FONT = None


def localize(ko, en):
    return ko if FONT else en


def table(folder, name):
    with (folder / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def style():
    global FONT
    for path in (
        Path(os.environ.get("CURVE_FONT", "malgun.ttf")),
        Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf"),
    ):
        if path.exists():
            font_manager.fontManager.addfont(path)
            if path.with_name("malgunbd.ttf").exists():
                font_manager.fontManager.addfont(path.with_name("malgunbd.ttf"))
            FONT = font_manager.FontProperties(fname=path).get_name()
            break
    if FONT:
        plt.rcParams["font.family"] = FONT
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.unicode_minus": False,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": LINE,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "grid.color": LINE,
            "grid.linewidth": 0.7,
        }
    )


def labels():
    return dict(
        old28=localize("기존 28열", "Original 28"),
        base25=localize("기준 25열", "Baseline 25"),
        single=localize("주후보 20열", "Primary 20"),
        drop_P=localize("대비 제외 17열", "No support 17"),
        with_NF=localize("N·F 추가 22열", "N and F 22"),
        append=localize("기존 확장 35열", "Extended 35"),
        soft_rgb=localize("확률·대비 12열", "Confidence 12"),
        drop_LR=localize("좌우 제외 18열", "No L/R 18"),
    )


def header(fig, kicker, title):
    fig.text(0.05, 0.94, kicker, fontsize=10, weight="bold", color=GOOD)
    fig.text(0.05, 0.865, title, fontsize=18, weight="bold")


def save(fig, folder, name):
    with (folder / (name + ".png")).open("xb") as stream:
        fig.savefig(stream, dpi=165, format="png", facecolor="white")
    plt.close(fig)


def mainplot(folder):
    info = {(r["round"], r["model"]): r for r in table(folder, "performance")}
    labs = labels()
    fig = plt.figure(figsize=(12, 7.5))
    header(
        fig,
        "CURVE     /     15K-NEW   ·   CUM      /      45,000 " + localize("프레임", "frames"),
        localize(
            "검수량을 9,000장으로 고정했을 때의 오류 발견 수와 IoU 추정 오차",
            "Critical errors found and IoU accuracy at 9,000 reviews",
        ),
    )
    axes = [fig.add_axes([0.16, 0.18, 0.34, 0.56]), fig.add_axes([0.61, 0.18, 0.34, 0.56])]
    for ax, key, title in zip(
        axes,
        ("found", "MAE"),
        (
            localize("주요 오류 발견 수  ·  높을수록 좋음", "Critical hits  /  higher is better"),
            localize("전체 차선 IoU MAE  ·  낮을수록 좋음", "Whole-frame IoU MAE  /  lower is better"),
        ),
    ):
        values = [float(info["CUM", k][key]) for k in labs]
        pos = np.arange(len(labs))
        ax.barh(pos, values, height=0.58, color=[COLORS[k] for k in labs])
        ax.set_yticks(pos, labels=labs.values() if key == "found" else [""] * len(labs))
        ax.set_xlim(0, max(values) * 1.25)
        ax.set_ylim(len(pos) - 0.45, -0.55)
        ax.set_title(title, loc="left", pad=15)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        for j, v in enumerate(values):
            ax.text(
                v + max(values) * 0.023,
                j,
                f"{v:,.0f}" if key == "found" else f"{v:.5f}",
                va="center",
                weight="bold" if j == 2 else "regular",
            )
    fig.text(
        0.05,
        0.08,
        localize(
            "R1~R3에서 각각 15,000장 중 3,000장 검수    /    주요 오류 6,399장    /    IoU가 정의된 44,189장으로 MAE 계산",
            "3,000 reviews per round    /    6,399 critical frames    /    44,189 defined IoUs",
        ),
        color=MUTED,
    )
    save(fig, folder, "comparison")


def budgetplot(folder):
    budget = table(folder, "budgets")
    calibration = table(folder, "calibration")
    fig = plt.figure(figsize=(12, 6.3))
    header(
        fig,
        "CURVE     /     15K-NEW   ·   CUM",
        localize(
            "검수량에 따른 오류 회수율과 IoU 예측 구간별 실제값",
            "Review budgets and IoU prediction reliability",
        ),
    )
    labs = labels()
    a, b = fig.add_axes([0.08, 0.19, 0.39, 0.52]), fig.add_axes([0.58, 0.19, 0.36, 0.52])
    a.axvline(20, color=MUTED, ls="--", lw=1)
    b.plot([0, 1], [0, 1], ls="--", lw=1, color=MUTED)
    for k in ("old28", "base25", "single", "append"):
        subset = [r for r in budget if r["round"] == "CUM" and r["model"] == k]
        opts = dict(color=COLORS[k], label=labs[k], marker="o", ms=4.4, lw=2.4 if k == "single" else 1.6)
        a.plot(
            [float(r["budget_pct"]) for r in subset], [100 * float(r["recall"]) for r in subset], **opts
        )
        subset = [
            r for r in calibration if r["round"] == "CUM" and r["model"] == k and int(r["n"]) >= 30
        ]
        b.plot([float(r["prediction"]) for r in subset], [float(r["observed"]) for r in subset], **opts)
    for ax in (a, b):
        ax.grid()
        ax.set_axisbelow(True)
    a.set_xticks([5, 10, 15, 20, 25, 30, 40])
    a.set_xlabel(localize("검수 비율 (%)", "Reviewed (%)"))
    a.set_title(localize("주요 오류 회수율 (%)", "Critical recall (%)"), pad=12, loc="left")
    b.set_title(localize("평균 실제 IoU", "Mean observed IoU"), pad=12, loc="left")
    b.set_xlabel(localize("평균 예측 IoU", "Mean predicted IoU"))
    b.set(xlim=(0, 1), ylim=(0, 1))
    fig.legend(
        *a.get_legend_handles_labels(), ncol=4, loc="center", bbox_to_anchor=(0.5, 0.795), frameon=False
    )
    fig.text(
        0.05,
        0.045,
        localize(
            "모든 검수량에 같은 순위 적용    /    예측 IoU를 0.1 간격으로 나눠 표본이 30장 이상인 구간만 표시",
            "Fixed ranks    /    Mean IoU per 0.1 prediction bin with at least 30 samples",
        ),
        color=MUTED,
    )
    save(fig, folder, "budget")


def ablation(folder):
    info = {r["model"]: r for r in table(folder, "performance") if r["round"] == "CUM"}
    names = {
        "drop_L": ("밝기·질감 제거", "Remove light / texture"),
        "drop_A": ("근·원거리 크기 제거", "Remove near / far size"),
        "drop_S": ("근·원거리 Q 제거", "Remove near / far Q"),
        "drop_P": ("차선 위 대비 제거", "Remove paint support"),
        "drop_U": ("놓친 밝은 선 제거", "Remove uncovered ridges"),
        "drop_classes": ("정지선·황색 비중 제거", "Remove stop / yellow"),
        "drop_LR": ("좌우 크기 제거", "Remove left / right size"),
        "drop_Y": ("상하 크기 제거", "Remove vertical size"),
        "drop_vertQ": ("상하 Q 제거", "Remove vertical Q"),
        "with_D": ("불일치 차분 추가", "Add N minus F"),
        "with_NF": ("불일치 N·F 추가", "Add N and F"),
        "with_area": ("좌우 주행가능 비율 추가", "Add left / right drivable area"),
    }
    fig = plt.figure(figsize=(12, 7.8))
    header(
        fig,
        "CURVE     /     15K-NEW   ·   CUM     /     ABLATION",
        localize(
            "20열에서 한 그룹만 바꿨을 때의 성능 변화",
            "Changes from the primary 20 inputs, one block at a time",
        ),
    )
    a, b = fig.add_axes([0.225, 0.145, 0.315, 0.605]), fig.add_axes([0.625, 0.145, 0.315, 0.605])
    for ax, k, sign, title in (
        (a, "found", 1, localize("발견 수 증가 (장)", "Increase in hits")),
        (b, "MAE", -100, localize("MAE 감소 (×100)", "Decrease in MAE (×100)")),
    ):
        vals = np.array([sign * (float(info[s][k]) - float(info["single"][k])) for s in names])
        lim = max(abs(vals)) * 1.34 + 0.01
        y = np.arange(len(vals))
        ax.barh(y, vals, color=np.where(vals >= 0, GOOD, LOSS), height=0.54)
        ax.axvline(0, color=MUTED, lw=0.9)
        ax.axhline(8.5, color=LINE)
        ax.set(xlim=(-lim, lim), ylim=(len(vals) - 0.4, -0.6))
        ax.set_yticks(y, [localize(*x) for x in names.values()] if ax == a else [""] * len(y))
        ax.set_title(title, pad=18)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        for j, v in enumerate(vals):
            ax.text(
                v + (0.035 if v >= 0 else -0.035) * lim,
                j,
                f"{v:+.0f}" if k == "found" else f"{v:+.3f}",
                va="center",
                ha="left" if v >= 0 else "right",
                fontsize=9,
            )
    fig.text(
        0.06,
        0.045,
        localize(
            "두 축 모두 오른쪽이 개선    /    같은 적합·보정 자료로 GP를 다시 학습    /    검수량 20% 유지",
            "Right is better for both metrics    /    Separately refitted GPs    /    Fixed 20% review rate",
        ),
        color=MUTED,
    )
    save(fig, folder, "ablation")


def transfer(folder):
    """Contrast held-out results against the same locked 20-column reference."""
    perf = {(r["round"], r["model"]): r for r in table(folder, "performance")}
    fixed = {(r["model"], r["metric"]): float(r["value"]) for r in table(folder, "fixed_paired")}
    labs = {
        "drop_P": ("17열 · 차선 위 대비 제외", "17 / no paint support"),
        "drop_LR": ("18열 · 좌우 크기 제외", "18 / no side sizes"),
        "soft_rgb": ("12열 · 확률과 대비", "12 / confidence"),
        "hits_extra": ("22열 · 밝기 변형", "22 / extra view"),
        "with_D": ("21열 · 차분 D 추가", "21 / add D"),
        "with_NF": ("22열 · N과 F 추가", "22 / add N, F"),
        "with_area": ("22열 · 주행가능 비율 추가", "22 / add drive areas"),
    }

    def values(key, metric):
        a = [float(perf[r, key][metric]) for r in ("CUM", "TN")]
        if metric == "precision":
            a.append(fixed[key, "found"] / 432)
        else:
            a.append(fixed[key, metric])
        return np.array(a)

    fig = plt.figure(figsize=(12.6, 6.8))
    header(
        fig,
        "CURVE    /    TRANSFER    /    20% " + localize("검수", "REVIEWED"),
        localize(
            "20열 대비 성능 변화는 평가 도로와 시간대에 따라 달라졌다",
            "Differences from the primary 20 by evaluation set",
        ),
    )
    for j, metric in enumerate(("precision", "MAE")):
        ax = fig.add_axes([0.246 + 0.383 * j, 0.185, 0.330, 0.50])
        sign = 1 if j == 0 else -1
        diff = np.stack([sign * 100 * (values(k, metric) - values("single", metric)) for k in labs])
        for y, row in enumerate(diff):
            for x, v in enumerate(row):
                c = GOOD if v >= 0 else LOSS
                lvl = min(1, abs(v) / (6 if j == 0 else 1.5))
                ax.add_patch(
                    plt.Rectangle(
                        (x - 0.49, y - 0.482),
                        0.98,
                        0.964,
                        facecolor=c,
                        edgecolor="none",
                        alpha=0.04 + 0.9 * lvl,
                    )
                )
                ax.text(
                    x,
                    y,
                    f"{v:+.2f}" if j == 0 else f"{v:+.3f}",
                    ha="center",
                    va="center",
                    color="white" if lvl > 0.65 else INK,
                    weight="bold",
                )
        ax.set(xlim=(-0.5, 2.5), ylim=(len(labs) - 0.5, -0.5))
        ax.set_xticks(
            range(3), ["CUM", localize("전환·야간", "TN"), localize("고정 3개 도로", "3 fixed roads")]
        )
        ax.xaxis.tick_top()
        ax.set_yticks(
            range(len(labs)), [localize(*v) for v in labs.values()] if j == 0 else [""] * len(labs)
        )
        ax.set_title(
            localize("검수 정밀도 증가 (%p)", "Precision gain (pp)")
            if j == 0
            else localize("IoU MAE 감소 (×100)", "IoU MAE decrease (×100)"),
            pad=18,
        )
        for side in ax.spines.values():
            side.set_visible(False)
    fig.text(
        0.05,
        0.09,
        localize(
            "초록색 양수는 개선, 적갈색 음수는 악화    /    각 집합의 20열과 비교    /    고정 시험은 같은 2,160장에 대한 네 부모 성적의 평균",
            "Green indicates improvement over 20. The fixed set averages four parents on the same 2,160 frames.",
        ),
        color=MUTED,
    )
    save(fig, folder, "transfer")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    style()
    for draw in (mainplot, budgetplot, ablation, transfer):
        draw(args.report)
