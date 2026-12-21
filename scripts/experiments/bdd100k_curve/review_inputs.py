"""Collect model inputs. Supervised labels are confined to designated calibration pools."""

import time
from pathlib import Path

import numpy as np
from bddio import D, R, check, readrows, save, seal, sha, verify
from medium_plan import HASHES, U
from medium_rank import count, ground, overlap
from review_plan import FRESH, Q


def load(p):
    with np.load(p) as z:
        return dict(z)


def manifest(split):
    return readrows((Q if split == FRESH else D) / f"{split}.csv")


def prepare(split):
    file = Q / (split + "_inputs.npz")
    marker = Q / (split + "_inputs.done")
    if marker.exists():
        verify(marker)
        return
    meta = verify(Q / "features" / (split + ".done"))
    check(meta["weights"] == HASHES, "weight drift")
    check(
        meta["code"] == sha(Path(__file__).with_name("review_extract.py")),
        "changed extraction",
    )
    ids = np.array([r["id"] for r in manifest(split)])
    fit = np.zeros(len(ids), bool)
    if split == "val":
        part = readrows(U / "partition.csv")
        np.testing.assert_array_equal(ids, [r["id"] for r in part])
        fit = np.array([r["role"] == "cal" for r in part])
        check(fit.sum() == 2000, "wrong calibration partition")
    if split == "gp":
        fit[:] = True
    if np.any(fit):
        gt = ground(ids[fit], split)
        verify(U / "features" / (split + ".done"))
    names = ["b0", "public"] if split == "val" else ["b0"]
    xs = {m: [] for m in names}
    ts = {m: [] for m in names}
    j = k = 0
    for rel in sorted(meta["sha256"]):
        p = R / rel
        z = load(p)
        n = len(z["ids"])
        np.testing.assert_array_equal(z["ids"], ids[j : j + n])
        mask = fit[j : j + n]
        size = mask.sum()
        if split != FRESH:
            original = load(U / "features" / p.name)
            np.testing.assert_array_equal(z["ids"], original["ids"])
        for m in names:
            pred = z["p_" + m]
            x = z["x_" + m]
            check(x.shape == (n, 24) and np.isfinite(x).all(), "invalid observation")
            np.testing.assert_array_equal(pred.any(axis=1), x[:, 11])
            if split != FRESH:
                np.testing.assert_array_equal(pred, original["p_" + m])
                np.testing.assert_allclose(
                    x[:, :11], original["x_" + m], atol=1e-10, rtol=0
                )
            xs[m].append(x)
            if size:
                pix = gt[k : k + size]
                tp = count(pred[mask] & pix)
                ts[m].append(
                    np.column_stack((tp, count(pred[mask]) - tp, count(pix) - tp))
                )
        j += n
        k += size
    check(j == len(ids) and k == fit.sum(), "misaligned")
    out = dict(ids=ids, fit=fit)
    for m in names:
        out["x_" + m] = np.concatenate(xs[m])
        if ts[m]:
            out["t_" + m] = np.concatenate(ts[m])
    save(file, **out)
    seal(
        marker,
        [file, Q / "features" / (split + ".done"), Q / "plan.done"],
        unix=time.time(),
        num=len(ids),
        labeled=int(k),
    )
    print(split, "features", len(ids), "calibration labels", k, flush=True)


def case_data(case):
    m, group = case.split("_")
    src = "val" if group == "val" else "gp"
    dst = "val" if group == "val" else FRESH
    a = load(Q / (src + "_inputs.npz"))
    b = load(Q / (dst + "_inputs.npz"))
    ids = a["ids"][a["fit"]]
    xt = a["x_" + m][a["fit"]]
    y = overlap(a["t_" + m])
    test = b["ids"][~b["fit"]]
    xv = b["x_" + m][~b["fit"]]
    check(len(ids) == len(y) and not set(ids).intersection(test), "calibration leakage")
    check(len(test) == len(np.unique(test)) and len(test) % 5 == 0, "test IDs")
    hashes = {r["id"]: r["sha256"] for s in {src, dst} for r in manifest(s)}
    check(
        not {hashes[i] for i in ids}.intersection(hashes[j] for j in test),
        "duplicate JPEG",
    )
    return ids, xt, y, test, xv


if __name__ == "__main__":
    verify(Q / "plan.done")
    for split in ("gp", "val", FRESH):
        prepare(split)
