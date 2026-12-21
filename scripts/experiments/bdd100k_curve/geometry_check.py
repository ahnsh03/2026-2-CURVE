"""Recount each arm from the saved per-frame ledger and check exposure."""

import numpy as np
from bddio import C, D, check, read, readrows, verify, write
from geometry_context import BRANCHES, GRID, HELD, PHASE, H
from geometry_rank import data


def verify_pca():
    fit = data("gp")
    loc = fit["local"]
    check(loc.shape == (5000, 44), "grid size")
    lookup = {i: j for j, i in enumerate(fit["ids"])}
    out = {}
    for x in read(H / "models.json"):
        if not x["name"].startswith("pca23_"):
            continue
        with np.load(H / "models" / (x["name"] + "_pca.npz")) as pars:
            check(x["ids"] == pars["ids"].tolist(), "wrong PCA training set")
            t = loc[[lookup[k] for k in x["ids"]]].astype(float)
            np.testing.assert_allclose(t.mean(0), pars["mean"], atol=1e-10)
            np.testing.assert_allclose(t.std(0), pars["sd"], atol=1e-10)
            u = (t - pars["mean"]) / pars["sd"]
            fraction = np.var(u @ pars["basis"].T, axis=0).sum() / u.var(0).sum()
            np.testing.assert_allclose(fraction, pars["explained"], atol=1e-9)
            out[x["name"]] = float(fraction)
    check(len(out) == 4, "PCA records")
    return out


def main():
    verify(C / f"{PHASE}_rank.done")
    verify(C / f"{PHASE}_evaluated.done")
    summary = readrows(H / "comparison.csv")
    stats = readrows(H / "by_seed.csv")
    checked = 0
    for split in (HELD, "val"):
        led = readrows(H / (split + "_ledger.csv"))
        ids = [t["id"] for t in led]
        check(ids == [t["id"] for t in readrows(D / (split + ".csv"))], "ID order")
        truth = np.array([float(t["iou"]) for t in led])
        event = np.array([t["event"] == "True" for t in led])
        for arm in BRANCHES:
            row = next(t for t in summary if t["branch"] == arm and t["split"] == split)
            rec = [r for r in stats if r["branch"] == arm and r["split"] == split]
            check(len(rec) == 4, "missing fit")
            if GRID:
                chosen = (
                    np.array([int(a["rank_Entropy"]) for a in led]) <= len(led) // 5
                )
                check(
                    int(row["entropy_hits"]) == event[chosen].sum()
                    and int(row["entropy_low_hits"]) == (truth[chosen] < 0.25).sum(),
                    "entropy ledger",
                )
            err = []
            for r in rec:
                k = f"{arm}_{r['mode']}_{r['seed']}"
                pred = np.array([float(t[k]) for t in led])
                ix = np.array([int(t["rank_" + k]) for t in led])
                np.testing.assert_array_equal(np.sort(ix), np.arange(1, len(ids) + 1))
                np.testing.assert_array_equal(np.argsort(ix), np.lexsort((ids, pred)))
                sel = ix <= len(led) // 5
                check(
                    int(r["hits"]) == event[sel].sum()
                    and int(r["low_hits"]) == (truth[sel] < 0.25).sum(),
                    "wrong counts",
                )
                if r["mode"] == "iou":
                    err.append(np.nanmean(np.abs(truth - pred)))
                    check(np.isclose(err[-1], float(r["mae"])), "wrong error")
                checked += 1
            check(np.isclose(np.mean(err), float(row["mae"])), "wrong mean")
    write(
        C / f"{PHASE}_audit.json",
        dict(
            verified=checked,
            pca=verify_pca() if GRID else {},
            summaries=len(summary),
            baseline_drift={
                s: verify(C / f"{PHASE}_{s}.done")["drift"] for s in ("gp", "val")
            },
        ),
    )
    print("Verified", checked, "arm and budget rows.")


if __name__ == "__main__":
    main()
