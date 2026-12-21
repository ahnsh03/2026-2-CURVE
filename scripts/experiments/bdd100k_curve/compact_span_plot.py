"""Side-by-side distributions of measured horizontal positive spans. No fit or rescaling of masks."""

import numpy as np
from bddio import readrows, verify, check
from review_visuals import A, SUB, INK, TEAL, OCHRE, title, export, init, plt


def main():
    init()
    verify(A / "mask_support.done")
    samples = readrows(A / "mask_support_photos.csv")
    records = {(r["kind"], r["split"]): r for r in readrows(A / "mask_support.csv")}
    fig = plt.figure(figsize=(13.5, 6.55))
    title(
        fig,
        "정답 마스크와 모델 출력의 가로 길이 분포",
        "BDD100K  ·  GP 적합 후보 5,000장과 검증 사진 10,000장  ·  각 마스크에서 가로로 이어진 차선 픽셀 수의 중앙값",
    )
    series = [
        ("native_gt", "원본 정답", "1,280 × 720"),
        ("linear_gt", "채점용 정답", "640 × 360"),
        ("public_pred", "공개 Medium 예측", "640 × 360"),
    ]
    for j, (kind, label, size) in enumerate(series):
        x0 = 0.075 + j * 0.315
        ax = fig.add_axes([x0, 0.275, 0.256, 0.402])
        fig.text(x0, 0.777, label, fontsize=13.1, weight="bold", color=INK)
        fig.text(x0, 0.727, size, fontsize=10.3, color=SUB)
        for split, color, style in [("gp", OCHRE, "--"), ("val", TEAL, "-")]:
            v = np.array(
                [
                    float(row["median_span"])
                    for row in samples
                    if row["kind"] == kind and row["split"] == split
                ]
            )
            xs = np.sort(v[np.isfinite(v)])
            tab = records[kind, split]
            check(
                len(xs) == int(tab["nonempty"])
                and np.median(xs) == float(tab["median_span"]),
                "table mismatch",
            )
            legend = "train 적합 후보" if split == "gp" else "val 검증 사진"
            ax.step(
                np.r_[0, xs],
                np.arange(len(xs) + 1) * 100 / len(xs),
                where="post",
                color=color,
                lw=2.1,
                ls=style,
                label=legend,
            )
            median = np.median(xs)
            transform = ax.transAxes
            ax.text(
                0.03 if split == "gp" else 0.54,
                -0.29,
                f"{'train' if split == 'gp' else 'val'}  {median:g} px",
                transform=transform,
                fontsize=11.4,
                color=color,
                weight="bold",
            )
        ax.axhline(50, ls=":", lw=1.0, color=SUB, zorder=-1)
        ax.set(
            xlim=(0, 40),
            ylim=(0, 102),
            xticks=[0, 10, 20, 30, 40],
            yticks=(0, 25, 50, 75, 100),
        )
        ax.grid(axis="y", alpha=0.18)
        ax.tick_params(length=0, pad=6)
        if j == 0:
            ax.set_ylabel("누적 사진 비율 (%)", fontsize=10)
        if j == 2:
            fig.legend(
                *ax.get_legend_handles_labels(),
                loc="upper right",
                bbox_to_anchor=(0.969, 0.977),
                ncol=2,
                frameon=False,
                fontsize=11,
            )
    fig.text(
        0.036,
        0.083,
        "가로축은 사진별 중앙값(px), 세로축은 그 값 이하인 사진의 비율이다. 아래 숫자는 각 분할에서 사진별 중앙값의 중앙값이다.",
        color=SUB,
        fontsize=10.4,
    )
    fig.text(
        0.036,
        0.031,
        "마스크가 비어 있는 사진은 해당 곡선에서 제외했다. 선 방향과 장면 구성에 영향을 받는 영상상의 길이로, 실제 도색 폭이나 라벨 오류를 판단할 수 없다.",
        color=SUB,
        fontsize=10.4,
    )
    export(fig, "mask_support")


if __name__ == "__main__":
    main()
