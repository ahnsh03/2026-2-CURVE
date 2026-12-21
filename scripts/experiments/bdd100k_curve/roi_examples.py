"""Diagnostic view of camera-specific boundaries and equal rectangles."""

import numpy as np
from bddio import A, C, D, Pictures, V, check, readrows, roi, rows, verify
from cases import TP, show
from plots import SUB, board, finish


def run():
    verify(C / "geometry_evaluated.done")
    verify(C / "labels.done")
    imgs = Pictures("val")
    table = readrows(A / "bdd_ledger.csv")
    with np.load(D / "val_labels.npz") as f:
        np.testing.assert_array_equal(f["ids"], imgs.ids)
        masks = f["lane"]
    regions = roi()
    hood = regions == 8
    selected = []
    count = np.concatenate(
        [
            np.unpackbits(masks[j : j + 256], axis=1)[:, hood.ravel()].sum(1)
            for j in range(0, len(table), 256)
        ]
    )
    check((count > 0).sum() == 3901, "unexpected annotation coverage")
    f = board(
        "12    /    CAMERA VIEW",
        "A camera boundary can hide lane information",
        "Teal pixels mark the same annotations in each column. The overlay is used for inspection only.",
    )
    for j, label in enumerate(
        ["Fixed simulator regions", "Equal rectangles", "Whole image"]
    ):
        f.text(0.055 + 0.3 * j, 0.708, label, weight="bold", size=15)
    for row, tag in enumerate(["daytime", "night"]):
        keep = np.array(
            [v["timeofday"] == tag and v["scene"] == "highway" for v in table]
        ) & (count >= 200)
        subset = np.flatnonzero(keep)
        j = subset[
            np.argmin(abs(count[subset].astype(float) - np.median(count[subset])))
        ]
        record = dict(
            id=imgs.ids[j],
            time=tag,
            scene=table[j]["scene"],
            gt=int(table[j]["gt"]),
            gt_in_hood=int(count[j]),
            subset="highway and at least 200 GT pixels in hood region",
            eligible=int(keep.sum()),
        )
        selected.append(record)
        y = np.unpackbits(masks[j]).reshape(360, 640).astype(bool)
        rgb = show(imgs[j][12:372], [(y, TP)])
        bottom = 0.431 - row * 0.312
        for k in range(3):
            ax = f.add_axes([0.055 + k * 0.3, bottom, 0.286, 0.259])
            ax.imshow(rgb, interpolation="nearest")
            if k == 0:
                ax.contourf(
                    hood.astype(float),
                    levels=[0.5, 1.5],
                    colors=["#F78A45"],
                    alpha=0.31,
                )
                ax.contour(
                    hood.astype(float), levels=[0.5], colors=["#FF9D68"], linewidths=1.4
                )
                for i in [4, 5, 6, 7]:
                    ax.contour(
                        (regions == i).astype(float),
                        levels=[0.5],
                        colors=["#FFFFFF"],
                        linewidths=0.65,
                    )
                for y0 in [84.5, 168.5]:
                    ax.axhline(y0, c="white", lw=0.65)
                ax.plot([319.5, 319.5], [0, 169], c="white", lw=0.65)
            if k == 1:
                for y0 in [89.5, 179.5, 269.5]:
                    ax.axhline(y0, c="white", lw=0.8)
                ax.axvline(319.5, c="white", lw=0.8)
            ax.axis("off")
        f.text(
            0.06,
            bottom - 0.019,
            f"{tag.title()}    /    {imgs.ids[j]}    /    {count[j]:,} of {int(table[j]['gt']):,} annotated lane pixels fall inside the shaded hood area.",
            size=11.3,
            color=SUB,
        )
    rows(V / "roi_example_ids.csv", selected)
    finish(
        f,
        "roi_examples",
        "Two highway examples with lane pixels in the hood area. In the full validation set, this overlap occurred in 3,901 of 10,000 images.",
    )


if __name__ == "__main__":
    run()
