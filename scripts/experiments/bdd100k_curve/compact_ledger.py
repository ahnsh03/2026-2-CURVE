"""Export immutable, post-ranking audits of the seven-input GP. No fitting here."""

import time

import numpy as np

from bddio import D, R, check, readrows, rows, seal, verify
from review_compact import CASES, DEST
from review_inputs import load
from review_plan import SEEDS
from review_spatial import L, subset

A = R / "24_report"
BASE = "gp7_low"
PROTECTED = "gp7_low_mass90"


def split_outcomes(y, pred, gt):
    """Disjoint bins, so a total miss is never counted twice in the gain table."""
    blank = (pred == 0) & (gt == 0)
    miss = (pred == 0) & (gt > 0)
    low = y < 0.25
    np.testing.assert_array_equal(blank, np.isnan(y))
    check(not np.any(miss & ~low), "a total miss must have zero IoU")
    return dict(
        complete_miss=miss,
        low_nonempty=low & ~miss,
        both_empty=blank,
        other=np.isfinite(y) & ~low,
    )


def transitions(case, seed, obs, z, budget):
    raw, guard = (z[k] <= budget for k in [BASE, PROTECTED])
    groups = split_outcomes(obs["iou"], obs["pred"], obs["gt"])
    np.testing.assert_array_equal(sum(groups.values()), np.ones(len(raw)))
    check(raw.sum() == guard.sum() == budget, "budget changed")
    for name, where in {
        "kept": raw & guard,
        "entered": guard & ~raw,
        "removed": raw & ~guard,
        "neither": ~(raw | guard),
    }.items():
        yield dict(
            case=case,
            seed=seed,
            change=name,
            n=where.sum(),
            **{k: (where & mask).sum() for k, mask in groups.items()},
        )


def full_rows(meta, obs, ranks):
    for i, frame in enumerate(meta):
        row = dict(frame)
        for key in ("tp", "fp", "fn", "gt", "pred", "iou"):
            v = obs[key][i]
            row[key] = v if np.isfinite(v) else ""
        row["low"] = int(obs["iou"][i] < 0.25)
        row["complete_miss"] = int(row["pred"] == 0 and row["gt"] > 0)
        row["both_empty"] = int(row["pred"] == row["gt"] == 0)
        row["rank_confidence"] = ranks[SEEDS[0]]["confidence"][i]
        for seed, z in ranks.items():
            row[f"estimated_iou_{seed}"] = z["estimated"][i]
            for key in ("iou_gp7", "logit7_low", BASE, PROTECTED):
                row[f"rank_{key}_{seed}"] = z[key][i]
        yield row


def main():
    deps = [A / "matched.done", A / "compact.done", L / "val.done"]
    for path in deps:
        verify(path)
    marker = A / "ledger.done"
    if marker.exists():
        verify(marker)
        return
    facts = load(L / "val.npz")
    meta = readrows(D / "val_meta.csv")
    np.testing.assert_array_equal(facts["ids"], [r["id"] for r in meta])
    evidence, changes = [], []
    for case in CASES:
        det = case.split("_")[0]
        if case.endswith("_full"):
            ids = facts["ids"]
            obs = {
                k: facts[f"{det}_{k}"] for k in ("tp", "fp", "fn", "gt", "pred", "iou")
            }
            np.testing.assert_array_equal(obs["tp"] + obs["fp"], obs["pred"])
            np.testing.assert_array_equal(obs["tp"] + obs["fn"], obs["gt"])
            area = obs["tp"] + obs["fp"] + obs["fn"]
            recomputed = np.divide(
                obs["tp"], area, where=area > 0, out=np.full(len(ids), np.nan)
            )
            np.testing.assert_allclose(recomputed, obs["iou"], atol=1e-12, rtol=0)
        else:
            ids, obs = subset(case, False)
        k = len(ids) // 5
        ranks = {}
        for s in SEEDS:
            f = DEST / f"{case}_{s}.npz"
            evidence.append(f)
            z = ranks[s] = load(f)
            np.testing.assert_array_equal(z["ids"], ids)
            np.testing.assert_array_equal(
                z["confidence"], ranks[SEEDS[0]]["confidence"]
            )
            changed = list(transitions(case, s, obs, z, k))
            changes.extend(changed)
            check(sum(t["n"] for t in changed) == len(ids), "incomplete ledger")
            draw = DEST / "draws" / f"{s}.csv"
            for r in readrows(draw):
                if r["case"] != case or r["method"] not in (BASE, PROTECTED):
                    continue
                rows_in = ("kept", "removed" if r["method"] == BASE else "entered")
                hits = sum(
                    t["complete_miss"] + t["low_nonempty"]
                    for t in changed
                    if t["change"] in rows_in
                )
                check(hits == int(r["hits"]), "inconsistent changes")
        if case.endswith("_full"):
            out = A / f"{case}_review.csv"
            rows(out, full_rows(meta, obs, ranks))
            evidence.append(out)
    out = A / "guard_effect.csv"
    rows(out, changes)
    seal(
        marker, [out, *deps, *evidence], unix=time.time(), comparisons=len(changes) // 4
    )


if __name__ == "__main__":
    main()
