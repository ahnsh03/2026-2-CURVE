"""Frozen spatial proxy check with the same original lane predictions, no detector fitting."""

import time
from pathlib import Path

import numpy as np
from bddio import R, ROI, check, read, rows, save, seal, sha, verify, write
from medium_rank import ground
from metrics import score
from review_gp import infer, regress
from review_guard import W
from review_inputs import case_data, load
from review_plan import CASES, FRESH, Q, SEEDS
from review_rank import key
from role_rank import order

L = R / "22_spatial"
SPEC = dict(
    status="Post-hoc endpoint audit of existing 14_review / 16_omissions, on already inspected images.",
    question="Does prioritizing low strict IoU also prioritize spatial errors in the old monitoring task?",
    protocol="Keep all previous ranks. Add GP18 fitting the spatial event instead of low IoU on the exact same calibration draw. Rank without using evaluation GT. No new detector or threshold search.",
    source="Author linear binary mask at 640x360; strict IoU below .25; no true negatives credited if union empty. Tolerant F1 is diagnostic.",
    spatial="Reuse the frozen nine-region image layout and 1-pixel tolerance. Near FN if GT >=200 and recall <.80; near FP if predictions >=50 and precision <.80; upper+hood FP if predictions >=100 and precision <.80. Combine via OR, exclude far-only. No actual distance or safety inference.",
    budgets=[20, 10, 5],
    roi=sha(ROI),
    seeds=list(SEEDS),
    random="Analytic expectation for uniform random sampling; separate matched random draws.",
)


def setup():
    L.mkdir(exist_ok=True)
    if (L / "plan.done").exists():
        verify(L / "plan.done")
        check(read(L / "design.json") == SPEC, "plan mismatch")
        return
    verify(Q / "verify.done")
    verify(W / "eval.done")
    write(L / "design.json", SPEC)
    seal(
        L / "plan.done",
        [Q / "verify.done", W / "eval.done", L / "design.json"],
        unix=time.time(),
    )


def masks(split):
    marker = L / (split + ".done")
    if marker.exists():
        verify(marker)
        return
    d = load(Q / (split + "_inputs.npz"))
    ids = d["ids"]
    start = time.time()
    gt = ground(ids, "val" if split == "val" else "gp")
    files = sorted(verify(Q / "features" / (split + ".done"))["sha256"])
    out = {"ids": ids}
    for det in ("b0", "public") if split == "val" else ("b0",):
        pieces = []
        j = 0
        for f in files:
            batch = load(R / f)
            size = len(batch["ids"])
            np.testing.assert_array_equal(batch["ids"], ids[j : j + size])
            pieces.append(score(batch["p_" + det], gt[j : j + size]))
            j += size
            if j % 4096 == 0 or j == len(ids):
                print(split, det, j, round(time.time() - start, 1), flush=True)
        check(j == len(ids), "incomplete")
        for k in pieces[0]:
            out[det + "_" + k] = np.concatenate([p[k] for p in pieces])
        t = np.stack([out[det + "_" + k] for k in ("tp", "fp", "fn")], axis=1)
        fit = d["fit"]
        if fit.any():
            np.testing.assert_array_equal(t[fit], d["t_" + det])
        if (~fit).any():
            part = "val" if split == "val" else "fresh"
            truth = load(Q / f"{det}_{part}_truth.npz")
            np.testing.assert_array_equal(ids[~fit], truth["ids"])
            np.testing.assert_array_equal(t[~fit], truth["t"])
    path = L / (split + ".npz")
    save(path, **out)
    seal(
        marker,
        [path, L / "plan.done", Q / "features" / (split + ".done")],
        code=sha(Path(__file__)),
        unix=time.time(),
    )


def subset(case, fit):
    det, part = case.split("_")
    split = "val" if part == "val" else ("gp" if fit else FRESH)
    z = load(L / (split + ".npz"))
    mask = load(Q / (split + "_inputs.npz"))["fit"] == fit
    return z["ids"][mask], {
        k[len(det) + 1 :]: v[mask] for k, v in z.items() if k.startswith(det + "_")
    }


def ranking(case):
    marker = L / (case + "_rank.done")
    if marker.exists():
        verify(marker)
        return
    ids, xt, y, test, xv = case_data(case)
    old = load(Q / f"{case}_scores.npz")
    np.testing.assert_array_equal(test, old["ids"])
    ref, truth = subset(case, True)
    np.testing.assert_array_equal(ids, ref)
    np.testing.assert_allclose(y, truth["iou"], atol=0, rtol=0, equal_nan=True)
    r = {"ids": test}
    for seed in SEEDS:
        pick = np.random.default_rng(seed).permutation(len(xt))[:1400]
        model = regress(xt[pick], truth["event"][pick].astype(float), 18)
        r[f"gp18_spatial_{seed}"] = order(-infer(model, xv), test)
        r[f"uniform_{seed}"] = order(
            np.random.default_rng(seed).random(len(test)), test
        )
        for m in (
            "confidence",
            "entropy",
            "gp11",
            "gp11_event",
            "gp18_event",
            "logit18",
            "gp24_event",
        ):
            r[f"{m}_{seed}"] = old["rank_" + key(m, seed)]
        guard = load(W / f"{case}_{seed}.npz")
        np.testing.assert_array_equal(test, guard["ids"])
        for m in ("confidence_mass90", "gp18_event_mass90"):
            r[f"{m}_{seed}"] = guard[m]
    for k, v in r.items():
        if k != "ids":
            np.testing.assert_array_equal(np.sort(v), np.arange(1, len(test) + 1))
    path = L / (case + "_rank.npz")
    save(path, **r)
    seal(
        marker,
        [
            path,
            Q / (case + "_rank.done"),
            W / "rank.done",
            L / "plan.done",
            L / ("gp.done" if case.endswith("fresh") else "val.done"),
        ],
        unix=time.time(),
    )


def summarize():
    if (L / "summary.done").exists():
        verify(L / "summary.done")
        return
    raw, table, details = [], [], []
    for case in CASES:
        ids, t = subset(case, False)
        rank = load(L / (case + "_rank.npz"))
        np.testing.assert_array_equal(rank.pop("ids"), ids)
        low, event = t["low"], t["event"]
        n = len(low)
        details.append(
            dict(
                case=case,
                n=n,
                low=low.sum(),
                spatial=event.sum(),
                both=(low & event).sum(),
                only_spatial=(event & ~low).sum(),
                only_low=(low & ~event).sum(),
                neither=(~low & ~event).sum(),
                defined=np.isfinite(t["iou"]).sum(),
                mean_iou=np.nanmean(t["iou"]),
                f1_tol1=np.nanmean(t["f1"]),
                near_fn=t["near_fn"].sum(),
                near_fp=t["near_fp"].sum(),
                off_fp=t["off_fp"].sum(),
                far_only=(t["far"] & ~event).sum(),
            )
        )
        for target in ("event", "low", "near_fn", "near_fp", "off_fp"):
            error = t[target]
            e = int(error.sum())
            check(e > 0, "empty target")
            for b in SPEC["budgets"]:
                k = n * b // 100
                attrs = dict(
                    case=case,
                    target=target,
                    budget_pct=b,
                    n=n,
                    k=k,
                    total=e,
                    prevalence=e / n,
                    ceiling=min(k, e) * n / (e * k),
                )
                for m in sorted({name.rsplit("_", 1)[0] for name in rank}):
                    hits = []
                    for seed in SEEDS:
                        take = rank[f"{m}_{seed}"] <= k
                        h = int((take & error).sum())
                        check(take.sum() == k, "budget")
                        hits.append(h)
                        raw.append(
                            dict(
                                **attrs,
                                method=m,
                                seed=seed,
                                hits=h,
                                precision=h / k,
                                recall=h / e,
                                lift=h * n / (k * e),
                            )
                        )
                    h = np.mean(hits)
                    table.append(
                        dict(
                            **attrs,
                            method=m,
                            mean_hits=h,
                            precision=h / k,
                            recall=h / e,
                            lift=h * n / (k * e),
                            delta_pp=100 * (h / k - e / n),
                        )
                    )
    rows(L / "all_seeds.csv", raw)
    rows(L / "comparison.csv", table)
    rows(L / "overlap.csv", details)
    seal(
        L / "summary.done",
        [
            L / f
            for f in (
                "all_seeds.csv",
                "comparison.csv",
                "overlap.csv",
                "plan.done",
                "gp.done",
                "val.done",
                FRESH + ".done",
            )
        ]
        + [L / (case + "_rank.done") for case in CASES],
        code=sha(Path(__file__)),
        unix=time.time(),
    )
    print("recount matched", details, flush=True)


def main():
    setup()
    masks("gp")
    ranking("b0_fresh")
    masks("val")
    for case in ("public_val", "b0_val"):
        ranking(case)
    masks(FRESH)
    summarize()


if __name__ == "__main__":
    main()
