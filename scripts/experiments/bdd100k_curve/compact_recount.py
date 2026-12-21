"""Recompute changed single-image masks and their original GT, including near thresholds."""

import time
import numpy as np
from bddio import R, check, readrows, rows, seal, verify
from compact_plan import ROOT
from compact_single import DETS, RANKS
from medium_rank import ground
from metrics import score
from review_compact import DEST
from review_inputs import load
from review_plan import Q, SEEDS
from review_spatial import L


def main():
    verify(ROOT / "eval.done")
    verify(L / "val.done")
    verify(Q / "features" / "val.done")
    if (ROOT / "recount.done").exists():
        verify(ROOT / "recount.done")
        return
    labels = load(L / "val.npz")
    ids = labels["ids"]
    gt = ground(ids, "val")
    all_rows = []
    decisions = []
    changes = []
    for m in DETS:
        for b in (16, 1):
            start = time.time()
            blocks = verify(ROOT / "features" / f"{m}_{b}.done")
            i = 0
            found = []
            for f in sorted(blocks["sha256"]):
                p = R / f
                z = load(p)
                n = len(z["ids"])
                np.testing.assert_array_equal(z["ids"], ids[i : i + n])
                ref = load(Q / "features" / ("val_" + p.stem.split("_")[-1] + ".npz"))
                np.testing.assert_array_equal(z["ids"], ref["ids"])
                pb = z["packed"]
                rb = ref["p_" + m]
                for j in np.flatnonzero(np.any(pb != rb, axis=1)):
                    delta = np.flatnonzero(np.unpackbits(pb[j] ^ rb[j]))
                    for loc in delta:
                        changes.append(
                            dict(
                                detector=m,
                                batch=b,
                                image=ids[i + j],
                                x=loc % 640,
                                y=loc // 640,
                                predicted_before=np.unpackbits(rb[j])[loc],
                                predicted_after=np.unpackbits(pb[j])[loc],
                                label=np.unpackbits(gt[i + j])[loc],
                            )
                        )
                found.append(score(pb, gt[i : i + n]))
                i += n
            check(i == 10000, "partial recount")
            obs = {k: np.concatenate([a[k] for a in found]) for k in found[0]}
            prev = labels[m + "_iou"]
            f1 = labels[m + "_f1"]
            if b == 16:
                for k, x in obs.items():
                    np.testing.assert_equal(x, labels[m + "_" + k])
            a = obs["tp"].reshape(-1, 16).sum(1)
            d = (obs["tp"] + obs["fp"] + obs["fn"]).reshape(-1, 16).sum(1)
            all_rows.append(
                dict(
                    detector=m,
                    batch=b,
                    n=i,
                    changed_pixels=sum(
                        c["detector"] == m and c["batch"] == b for c in changes
                    ),
                    batch16_iou=np.mean(a / d),
                    image_iou=np.nanmean(obs["iou"]),
                    max_iou_change=np.nanmax(abs(obs["iou"] - prev)),
                    max_f1_change=np.nanmax(abs(obs["f1"] - f1)),
                    different_valid=(
                        np.isfinite(prev) != np.isfinite(obs["iou"])
                    ).sum(),
                    different_low=(labels[m + "_low"] != obs["low"]).sum(),
                    different_spatial=(labels[m + "_event"] != obs["event"]).sum(),
                )
            )
            for seed in SEEDS:
                val = load(ROOT / f"{m}_{b}_{seed}.npz")
                old = load(DEST / f"{m}_full_{seed}.npz")
                np.testing.assert_array_equal(ids, val["ids"])
                for name in RANKS:
                    key = "event" if name == "gp7_spatial" else "low"
                    chosen = val[name] <= 2000
                    earlier = old[name] <= 2000
                    decisions.append(
                        dict(
                            detector=m,
                            batch=b,
                            seed=seed,
                            policy=name,
                            target=key,
                            kept=(chosen & earlier).sum(),
                            entered=" ".join(ids[chosen & ~earlier]),
                            left=" ".join(ids[earlier & ~chosen]),
                            original_hits=(earlier & labels[m + "_" + key]).sum(),
                            frozen_hits=(chosen & labels[m + "_" + key]).sum(),
                            recomputed_hits=(chosen & obs[key]).sum(),
                            mae=np.nanmean(abs(val["estimated"] - obs["iou"])),
                        )
                    )
            print(m, b, round(time.time() - start, 1), flush=True)
    paths = []
    for name, records in [
        ("recount", all_rows),
        ("selection_diff", decisions),
        ("pixel_diff", changes),
    ]:
        dst = ROOT / (name + ".csv")
        if not records and name == "pixel_diff":
            dst.write_text(
                "detector,batch,image,x,y,predicted_before,predicted_after,label\n"
            )
        else:
            rows(dst, records)
        paths.append(dst)
    frozen = readrows(ROOT / "comparison.csv")
    check(len(frozen) == len(decisions) == 48, "missing rows")
    for r, d in zip(frozen, decisions, strict=True):
        check(
            r["method"] == d["policy"]
            and int(r["replay_hits"]) == d["frozen_hits"]
            and int(r["common"]) == d["kept"],
            "pending selections differ",
        )
    seal(
        ROOT / "recount.done",
        [ROOT / "eval.done", *paths],
        unix=time.time(),
        photos_scored=40000,
    )


if __name__ == "__main__":
    main()
