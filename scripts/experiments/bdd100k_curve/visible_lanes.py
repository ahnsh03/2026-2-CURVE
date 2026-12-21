"""Export manually chosen BDD100K examples from the frozen Medium review run."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from bddio import D, R, check, decode, digest, readrows, rows, sha, verify
from medium_plan import HASHES, SEEDS, U
from medium_rank import ground

# Pairs chosen visually *after* evaluation. These are not a new evaluation split.
PAIRS = (
    ("daylight", "Daytime lanes", "b2694461-db4f4470", "b9fdf8bf-9de2321b"),
    ("rain", "Wet roads", "b4632db3-9724d92c", "c6ebf831-45affcf4"),
    ("city", "City streets", "b2fbf86d-d5de82a4", "c5eb7f02-4de68c54"),
    ("winter", "Snow along the road", "c52a5080-7f1eba3f", "b3386c15-1c922cea"),
    ("night", "After dark", "c8c34ebe-756f7560", "bce2038a-e0f8e4ba"),
    ("double", "Double lines", "c4436054-d3c3dccf", "ba336fcb-f0afaac6"),
)
BUDGET = 2000
INK = "#10293a"
SLATE = "#456172"
ORANGE = "#af451c"
TEAL = "#006c62"
PRED = [0.0, 0.96, 0.93, 1.0]
TARGET = [1.0, 0.78, 0.10, 1.0]


def read_inputs(ids):
    report = R / "24_report"
    ledger = verify(report / "ledger.done")
    check("24_report/public_full_review.csv" in ledger["sha256"], "missing review")
    review = readrows(report / "public_full_review.csv")
    original = readrows(D / "val.csv")
    check(len(review) == len(original) == 10000, "wrong review population")
    order = [r["id"] for r in original]
    check(order == [r["id"] for r in review], "review order")
    check(len(set(order)) == 10000 and set(ids) <= set(order), "invalid sample IDs")
    meta = verify(U / "features/val.done")
    check(meta["weights"]["public"] == HASHES["public"], "wrong checkpoint")
    masks = {}
    for source in sorted(meta["sha256"]):
        with np.load(R / source) as part:
            picks = [(j, uid) for j, uid in enumerate(part["ids"]) if uid in ids]
            if picks:
                packed = part["p_public"]
                for j, uid in picks:
                    check(uid not in masks, "duplicate prediction")
                    masks[uid] = np.unpackbits(packed[j]).reshape(360, 640)
    check(set(masks) == set(ids), "missing predictions")
    gt = ground(ids, "val")
    with (D / "val.jpgs").open("rb") as stream:
        for uid, truth in zip(ids, gt):
            i = order.index(uid)
            src = original[i]
            stream.seek(int(src["offset"]))
            raw = stream.read(int(src["size"]))
            check(digest(raw) == src["sha256"], f"JPEG mismatch {uid}")
            yield raw, masks[uid], np.unpackbits(truth).reshape(360, 640), review[i]


def measure(raw, pred, gt, record):
    tp = int(np.count_nonzero(pred & gt))
    fp = int(pred.sum()) - tp
    fn = int(gt.sum()) - tp
    check(tp + fn > 0 and tp + fp > 0, "empty example mask")
    iou = tp / (tp + fp + fn)
    check(
        (tp, fp, fn) == tuple(int(record[k]) for k in ("tp", "fp", "fn"))
        and abs(iou - float(record["iou"])) < 1e-12,
        f"score mismatch {record['id']}",
    )
    ranks = {f"rank_gp7_low_{s}": int(record[f"rank_gp7_low_{s}"]) for s in SEEDS}
    return dict(
        **{k: record[k] for k in ("id", "weather", "timeofday", "scene")},
        jpeg_sha256=digest(raw),
        tp=tp,
        fp=fp,
        fn=fn,
        iou=iou,
        **ranks,
        selected_42=int(ranks["rank_gp7_low_42"] <= BUDGET),
        selected_seeds=sum(v <= BUDGET for v in ranks.values()),
    )


def panel(fig, x, y, width, rgb, mask=None, color=None):
    height = width * (9 / 16) * fig.get_figwidth() / fig.get_figheight()
    ax = fig.add_axes([x, y, width, height])
    ax.set_axis_off()
    extent = (0, 640, 0, 360)
    ax.imshow(rgb, extent=extent, interpolation="antialiased")
    if mask is not None:
        layer = np.asarray([[0, 0, 0, 0], color], dtype=np.float32)[mask]
        ax.imshow(layer, extent=extent, interpolation="nearest")
    return y + height


def export_pair(out, number, pair, pictures):
    slug, label = pair[:2]
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    fig.text(0.021, 0.916, label, color=INK, weight="bold", fontsize=26)
    fig.text(
        0.979,
        0.922,
        "BDD100K   /   TwinLiteNet+ Medium   /   GP review budget 20%",
        ha="right",
        color=SLATE,
        fontsize=13,
    )
    for x, title, col in zip(
        (0.02, 0.343, 0.666),
        ("Camera", "Lane prediction", "Reference mask"),
        (SLATE, TEAL, "#855600"),
    ):
        fig.text(x, 0.847, title, color=col, fontsize=15, weight="bold")
    for y, (rgb, pred, gt, row) in zip((0.508, 0.084), pictures):
        panel(fig, 0.02, y, 0.314, rgb)
        panel(fig, 0.343, y, 0.314, rgb, pred, PRED)
        panel(fig, 0.666, y, 0.314, rgb, gt, TARGET)
        msg = "Selected for review" if row["selected_42"] else "Outside review budget"
        fig.text(
            0.02,
            y - 0.043,
            row["file"].split("_")[0] + "   /   " + msg,
            fontsize=14,
            weight="bold",
            color=ORANGE if row["selected_42"] else SLATE,
        )
        fig.text(
            0.98,
            y - 0.043,
            f"Measured lane IoU   {row['iou']:.2%}",
            fontsize=14,
            weight="bold",
            ha="right",
            color=INK,
        )
    fig.savefig(
        out / "pairs" / f"{number:02}_{slug}.png",
        dpi=160,
    )
    plt.close(fig)


def export(out):
    for folder in ("rgb", "pairs", "masks"):
        (out / folder).mkdir()
    ids = [uid for pair in PAIRS for uid in pair[2:]]
    check(len(set(ids)) == len(ids), "duplicate scene")
    records = []
    inputs = iter(read_inputs(ids))
    gallery = plt.figure(figsize=(12, 23), facecolor="white")
    gallery.text(
        0.023,
        0.974,
        "BDD100K    /    Lane examples",
        fontsize=23,
        color=INK,
        weight="bold",
    )
    gallery.text(
        0.977,
        0.975,
        "Public Medium   ·   20% review budget",
        ha="right",
        fontsize=13,
        color=SLATE,
    )
    for n, pair in enumerate(PAIRS):
        images = []
        for j, uid in enumerate(pair[2:]):
            raw, pred, gt, record = next(inputs)
            check(record["id"] == uid, "wrong frame")
            rgb = decode(raw)[:, :, ::-1]
            tag = f"{len(records) + 1:02}_{pair[0]}"
            row = dict(file=tag + ".jpg", **measure(raw, pred, gt, record))
            records.append(row)
            (out / "rgb" / row["file"]).write_bytes(raw)
            for suffix, mask in (("prediction", pred), ("reference", gt)):
                plt.imsave(
                    out / "masks" / f"{tag}_{suffix}.png",
                    mask,
                    cmap="gray",
                    vmin=0,
                    vmax=1,
                )
            images.append((rgb, pred, gt, row))
            x = 0.023 + j * 0.485
            y = 0.822 - n * 0.159
            panel(gallery, x, y, 0.469, rgb)
            gallery.text(
                x,
                y - 0.012,
                f"{tag[:2]}   {pair[1]}",
                color=INK,
                fontsize=12,
                weight="bold",
            )
            decision = "Selected" if row["selected_42"] else "Not selected"
            gallery.text(
                x + 0.469,
                y - 0.012,
                f"{decision}   /   IoU {row['iou']:.2%}",
                fontsize=12,
                ha="right",
                color=ORANGE if row["selected_42"] else SLATE,
            )
        export_pair(out, n + 1, pair, images)
    gallery.savefig(out / "preview.jpg", dpi=120, pil_kwargs={"quality": 96})
    plt.close(gallery)
    rows(out / "cases.csv", records)
    (out / "README.md").write_text(
        "# BDD100K 차선이 보이는 실도로 사례\n\n"
        "사진은 평가 후 설명용으로 직접 골랐다. 전체 성능은 검증 10,000장 집계로 인용한다.\n\n"
        "- preview.jpg에서 번호를 고른다. rgb 폴더는 1280×720 원본 JPEG다.\n"
        "- pairs의 각 행은 원본, 공개 TwinLiteNet+ Medium 예측(청록), 저자 배포 정답(금색) 순이다. "
        "두 행은 서로 다른 사진이다.\n"
        "- masks는 평가에 쓴 640×360 이진 마스크다. 차선의 위치와 두께 모두 IoU에 영향을 준다. "
        "터널처럼 가는 선이 어긋난 경우 낮은 IoU를 차선 전체 미검출로 설명하지 않는다.\n"
        "- Selected는 train에서 적합한 7열 검수 GP의 시드 42 순위가 2,000위 이내라는 뜻이다. "
        "IoU는 마스크로 사후 확인한 실측값이다. 저품질 기준은 0.25 미만이다.\n"
        "- cases.csv에는 사진 ID, 원본 SHA-256, 태그, 픽셀 수, 실측 IoU, 시드별 순위가 있다.\n"
        f"- 공개 Medium SHA-256은 `{HASHES['public']}`이다.\n",
        encoding="utf-8",
    )
    files = sorted(p for p in out.rglob("*") if p.is_file())
    inventory = out / "SHA256SUMS"
    inventory.write_text("".join(f"{sha(p)}  {p.relative_to(out)}\n" for p in files))
    with ZipFile(out / "CURVE_BDD100K_visible_lanes.zip", "w", ZIP_STORED) as z:
        for path in files + [inventory]:
            z.write(path, path.relative_to(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=R / "31_visible_lanes")
    dest = parser.parse_args().out
    check(not dest.exists(), "output exists, choose another --out")
    with TemporaryDirectory(dir=dest.parent) as work:
        staging = Path(work) / "export"
        staging.mkdir()
        export(staging)
        staging.rename(dest)
    print(dest)
