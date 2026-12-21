"""Index original archives, audit splits and build GPU input caches on E."""

import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from bddio import (
    ROI,
    SEED,
    C,
    D,
    N,
    Pictures,
    binary,
    check,
    digest,
    read,
    readrows,
    roi,
    rows,
    save,
    seal,
    sha,
    temp,
    verify,
    write,
)

ARCH = Path(os.environ["DATA"]) / "archives"
FILES = ["bdd100k_images_100k", "ll_seg_annotations", "da_seg_annotations"]


def index(z, ext):
    d = {"train": {}, "val": {}}
    for f in z.infolist():
        p = Path(f.filename)
        part = p.parent.name
        if part not in d or p.suffix.lower() != ext or p.name.startswith("."):
            continue
        check(p.stem not in d[part], "duplicate id " + p.stem)
        d[part][p.stem] = f
    return d


def jpgs(z, idx):
    seen = {}
    for split in ("val", "train"):
        meta = D / (split + "_all.csv")
        if not meta.exists():
            result = []
            for k, f in sorted(idx[split].items(), key=lambda kv: kv[1].header_offset):
                raw = z.read(f)
                check(raw[:2] == b"\xff\xd8", "not JPEG " + k)
                result.append(dict(id=k, sha256=digest(raw), size=len(raw)))
            rows(meta, result)
        a = readrows(meta)
        check({x["id"] for x in a} == set(idx[split]), "mismatched image list")
        seen[split] = {x["id"]: x["sha256"] for x in a}
        print(
            split,
            len(a),
            "identical bytes",
            len(a) - len(set(seen[split].values())),
            flush=True,
        )
    return seen


def prepare():
    if (C / "prepare.done").exists():
        verify(C / "prepare.done")
        return
    source = {n: read(ARCH / (n + ".json")) for n in FILES}
    for n, s in source.items():
        check(s["crc"] and s["size"] == (ARCH / (n + ".zip")).stat().st_size, n)
    if (D / "sources.json").exists():
        check(source == read(D / "sources.json"), "source change")
    else:
        write(D / "sources.json", source)
    z, lane_zip, d = [zipfile.ZipFile(ARCH / (n + ".zip")) for n in FILES]
    im, la, dr = index(z, ".jpg"), index(lane_zip, ".png"), index(d, ".png")
    hm = jpgs(z, im)
    attr = {}
    for split in ("train", "val"):
        rgb = set(im[split])
        attr[split] = dict(
            rgb=len(rgb),
            lane=len(la[split]),
            drive=len(dr[split]),
            missing_lane=sorted(rgb - la[split].keys()),
            missing_drive=sorted(rgb - dr[split].keys()),
            extra_lane=sorted(la[split].keys() - rgb),
        )
    val = sorted(im["val"].keys() & la["val"].keys())
    hashes = set(hm["val"].values())
    both = set(im["val"]) & set(im["train"])
    dedup = []
    usable = []
    for k in sorted(im["train"].keys() & la["train"].keys() & dr["train"].keys()):
        h = hm["train"][k]
        if h in hashes or k in both:
            dedup.append(k)
        else:
            usable.append(k)
            hashes.add(h)
    check(len(usable) >= N + 7032 and len(val) >= 9000, "dataset unavailable")
    g = np.random.default_rng(SEED)
    g.shuffle(usable)
    groups = dict(
        qa=usable[:32],
        train=usable[32 : 32 + N],
        dev=usable[32 + N : 2032 + N],
        gp=usable[2032 + N : 7032 + N],
        val=val,
    )
    attr.update(
        duplicate_ids=sorted(both),
        removed_train=dedup,
        val_image_duplicates=len(val) - len(set(hm["val"][k] for k in val)),
        count={a: len(ids) for a, ids in groups.items()},
    )
    write(D / "audit.json", attr)
    print("split", attr["count"], "removed", len(dedup), flush=True)
    paths = [D / "sources.json", D / "audit.json"]
    for group, ids in groups.items():
        sub = "val" if group == "val" else "train"
        jp = D / (group + ".jpgs")
        csvp = D / (group + ".csv")
        paths.extend([jp, csvp])
        if not (jp.exists() and csvp.exists()):
            # Keep the concatenated JPEG bytes intact, including their original color encoding.
            rec = {}
            with open(temp(jp), "wb") as fo:
                for k in sorted(ids, key=lambda k: im[sub][k].header_offset):
                    b = z.read(im[sub][k])
                    check(digest(b) == hm[sub][k], k)
                    rec[k] = dict(
                        id=k, offset=fo.tell(), size=len(b), sha256=hm[sub][k]
                    )
                    fo.write(b)
            temp(jp).replace(jp)
            rows(csvp, [rec[k] for k in ids])
        check([e["id"] for e in readrows(csvp)] == ids, "split drift")
        if sub == "val":
            continue
        mp = D / (group + "_labels.npz")
        paths.append(mp)
        if not mp.exists():
            out = {}
            for archive, name, names in ((lane_zip, "lane", la), (d, "drive", dr)):
                masks = np.empty((len(ids), 28800), np.uint8)
                count = np.empty((len(ids), 3), int)

                def load(i):
                    k = ids[i]
                    m, n, v = binary(archive.read(names[sub][k]))
                    masks[i] = np.packbits(m)
                    count[i] = [n, int(m.sum()), v]

                with ThreadPoolExecutor(4) as pool:
                    for start in range(0, len(ids), 256):
                        list(pool.map(load, range(start, min(start + 256, len(ids)))))
                check(np.median(count[:, 1]) > 0, "degenerate labels " + name)
                out[name] = masks
                out[name + "_support"] = count
                print(
                    group,
                    name,
                    "median",
                    np.median(count, axis=0),
                    "disappeared",
                    ((count[:, 0] > 0) & (count[:, 1] == 0)).sum(),
                    flush=True,
                )
            save(mp, **out)
        if group == "qa":
            preview()
    seal(C / "prepare.done", paths, seed=SEED)
    print("prepared", flush=True)


def preview():
    imgs = Pictures("qa")
    masks = np.load(D / "qa_labels.npz")
    lanes, roads = [
        np.unpackbits(masks[k], axis=1).reshape(-1, 360, 640).astype(bool)
        for k in ("lane", "drive")
    ]
    border = cv2.morphologyEx(roi(), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    for page in range(4):
        pics = []
        for i in range(page * 8, (page + 1) * 8):
            rgb = imgs[i][12:-12].copy()
            a = rgb.copy()
            a[roads[i]] = a[roads[i]] * 0.6 + np.array([0, 80, 30])
            a[lanes[i]] = [255, 65, 50]
            a[border] = [255, 255, 255]
            v = np.hstack([rgb, a])
            cv2.putText(v, imgs.ids[i], (12, 27), 0, 0.65, (255, 255, 255), 2)
            pics.append(cv2.resize(v, (840, 236)))
        bgr = np.vstack(pics)[:, :, ::-1]
        check(cv2.imwrite(str(D / f"qa_{page}.jpg"), bgr), "QA")
    write(C / "qa_ready.json", dict(ids=imgs.ids.tolist(), roi=sha(ROI)))


if __name__ == "__main__":
    prepare()
