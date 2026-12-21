"""Use 50 more labels to close a daytime-only gap. Two paired real-photo tests."""

import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from bddio import D, R, check, digest, read, readrows, rows, seal, sha, verify, write
from review_blocks import DETECTORS, FOLDS, REPEAT, V, rotation_data, slices
from review_gp import infer, regress
from review_plan import SEEDS, THRESHOLD
from review_robust import stats
from review_shift import X
from role_gp import NOISE, kernel
from scipy.linalg import cholesky, solve_triangular

K = R / "21_acquisition"
SPEC = dict(
    status="New exploratory experiment after 18_shift on the same val IDs. No model deployment, no new test set.",
    goal="Can uncertainty find scarce night calibration examples without time, weather or scene as model inputs?",
    source="Same grouped folds and 3 seeds. Start with 650 daytime photos. Candidate pool 250 unique pictures drawn without replacement from the calibration side only: 225 daytime and 25 night. Review exactly 50 additional labels per arm, then refit GP11. The 20% task review budget remains 1600 of the other 8000.",
    arms="Uniform; lowest existing GP IoU estimate; lowest whole-frame luminance; highest GP latent variance; greedy posterior variance coverage with fixed current-day kernel; 50 day control; all 25 nights +25 days using metadata for reference only. Candidate labels only revealed after choices.",
    match="Additional paired contrast: exchange 25 day slots for 25 night shots matching weather AND scene tags exactly without replacement. Unspecified tags excluded for matching. Same 650 base and 25 shared day photos. Matching is observational, not causal.",
    endpoint="Number of night images acquired; night and all-image MAE and low-event recall in a fixed global 20% review, report daylight loss as well. Full n, no per-condition quota. Paired differences over rotations, no selection from test scores.",
)


def plan():
    K.mkdir(exist_ok=True)
    (K / "rotations").mkdir(exist_ok=True)
    if (K / "plan.done").exists():
        verify(K / "plan.done")
        check(read(K / "design.json") == SPEC, "changed stage")
        return
    verify(X / "summary.done")
    write(K / "design.json", SPEC)
    seal(
        K / "plan.done",
        [K / "design.json", X / "summary.done", V / "plan.done"],
        unix=time.time(),
    )


def groups(tr, time_of, weather, scene, seed):
    shuffled = np.random.default_rng(seed).permutation(tr)
    day = shuffled[time_of[shuffled] == "daytime"]
    night = shuffled[time_of[shuffled] == "night"]
    base = day[:650]
    pool = np.r_[day[650:875], night[:25]]
    pool = np.random.default_rng(seed + 100).permutation(pool)
    check(len(np.unique(np.r_[base, pool])) == 900 and len(pool) == 250, "bad pool")

    # Draw separate pairs from the same calibration side. Never use test features.
    def label(i):
        return weather[i], scene[i]

    choices = defaultdict(list)
    for i in day[675:]:
        choices[label(i)].append(i)
    pairs = []
    for i in night:
        k = label(i)
        if "unknown" not in k and choices[k]:
            pairs.append((choices[k].pop(), i))
            if len(pairs) == 25:
                break
    check(len(pairs) == 25, "few pairs")
    a, b = np.array(pairs).T
    check(all(label(i) == label(j) for i, j in zip(a, b)), "tag match")
    return base, pool, np.r_[day[650:675], a], np.r_[day[650:675], b]


def acquisition(fit, q):
    z = (q[:, fit["keep"]] - fit["mean"]) / fit["std"] / fit["length"]
    x = fit["xtrain"]
    A = kernel(x, x)[0]
    A.flat[:: len(x) + 1] += NOISE
    L = cholesky(A, lower=True, check_finite=False)
    B = kernel(z, x)[0]
    V = solve_triangular(L, B.T, lower=True, check_finite=False)
    S = kernel(z, z)[0] - V.T @ V
    top = np.argsort(-np.diag(S), kind="stable")[:50]
    used = np.zeros(len(z), bool)
    seq = []
    for _ in range(50):
        i = np.argmax(np.where(used, -np.inf, np.diag(S)))
        seq.append(i)
        used[i] = True
        S -= np.outer(S[:, i], S[:, i]) / (NOISE + S[i, i])
    check(np.diag(S).min() > -1.0e-8 and seq[0] == top[0], "posterior")
    return top, np.array(seq)


def choose(x, y_base, base, pool, a, b, seed, time_of):
    v = regress(x[base], y_base, 11)
    q = x[pool]
    top, seq = acquisition(v, q)
    choices = dict(
        uniform=pool[np.random.default_rng(seed + 101).permutation(len(pool))[:50]],
        low_iou=pool[np.argsort(infer(v, q), kind="stable")[:50]],
        dark=pool[np.argsort(q[:, 0], kind="stable")[:50]],
        top_variance=pool[top],
        greedy_variance=pool[seq],
    )
    # Only these controls can use acquisition-pool time metadata.
    day = pool[time_of[pool] == "daytime"]
    night = pool[time_of[pool] == "night"]
    choices.update(
        day=day[:50], tagged=np.r_[day[:25], night], matched_day=a, matched_night=b
    )
    for name, indices in choices.items():
        check(
            len(indices) == 50 and len(np.unique(np.r_[base, indices])) == 700,
            "reused labels",
        )
        if not name.startswith("matched"):
            check(np.isin(indices, pool).all(), "not in candidate pool")
    return choices


def measure(x, y, ix, ev, ids, hour):
    gp = regress(x[ix], y[ix], 11)
    est = infer(gp, x[ev]).clip(0.0, 1.0)
    selected = np.lexsort((ids[ev], est))[: len(ev) // 5]
    flag = np.zeros(len(ev), bool)
    flag[selected] = True
    true = y[ev]
    low = true < THRESHOLD
    out = {}
    for key, g in [
        ("all", np.ones(len(ev), bool)),
        ("night", hour[ev] == "night"),
        ("day", hour[ev] == "daytime"),
    ]:
        out[key + "_mae"] = np.nanmean(np.abs(true - est)[g])
        out[key + "_recall"] = (g & flag & low).sum() / (g & low).sum()
        out[key + "_selections"] = (g & flag).sum()
    return out


def summarize():
    verify(K / "acquisition.done")
    if (K / "summary.done").exists():
        verify(K / "summary.done")
        return
    full = defaultdict(list)
    paired = defaultdict(list)
    for i in range(REPEAT * FOLDS):
        path = K / "rotations" / f"{i:03d}.csv"
        verify(path.with_suffix(".done"))
        data = defaultdict(dict)
        for r in readrows(path):
            data[r["detector"], r["seed"]][r["method"]] = r
        for (m, s), arms in data.items():
            check(
                len(arms) == 9
                and int(arms["tagged"]["n_night"]) == 25
                and int(arms["day"]["n_night"]) == 0,
                "incomplete trial",
            )
            for name, r in arms.items():
                comp = "matched_day" if name == "matched_night" else "uniform"
                for k in (
                    "n_night",
                    "night_mae",
                    "day_mae",
                    "all_mae",
                    "night_recall",
                    "day_recall",
                    "all_recall",
                ):
                    full[m, name, k].append(float(r[k]))
                    paired[m, name, comp, k].append(float(r[k]) - float(arms[comp][k]))
    rows(K / "summary.csv", stats(full, ("detector", "method", "metric")))
    rows(K / "paired.csv", stats(paired, ("detector", "a", "b", "metric")))
    seal(
        K / "summary.done",
        [K / "acquisition.done", K / "summary.csv", K / "paired.csv"],
        unix=time.time(),
    )


def main():
    plan()
    z, data = rotation_data()
    tags = readrows(D / "val_meta.csv")
    np.testing.assert_array_equal(z["ids"], [t["id"] for t in tags])
    hour, wx, scene = [
        np.array([t[k] for t in tags]) for k in ("timeofday", "weather", "scene")
    ]
    markers = []
    start = time.time()
    for i in range(REPEAT * FOLDS):
        dst = K / "rotations" / f"{i:03d}.csv"
        marker = dst.with_suffix(".done")
        if marker.exists():
            check(verify(marker)["code"] == sha(Path(__file__)), "program drift")
            markers.append(marker)
            continue
        if time.time() > float(os.environ.get("BDD_ACQUISITION_END", "inf")):
            break
        tr, ev = slices(z, i // FOLDS, i % FOLDS)
        records = []
        for seed in SEEDS:
            base, pool, a, b = groups(tr, hour, wx, scene, seed)
            for m in DETECTORS:
                x, y = data[m]
                selections = choose(x, y[base], base, pool, a, b, seed, hour)
                for name, new in selections.items():
                    ix = np.r_[base, new]
                    check(np.isin(ix, tr).all(), "test used for calibration")
                    scores = measure(x, y, ix, ev, z["ids"], hour)
                    records.append(
                        dict(
                            detector=m,
                            seed=seed,
                            method=name,
                            n_night=(hour[new] == "night").sum(),
                            fit_sha=digest(ix.astype("<i4").tobytes()),
                            selected=" ".join(z["ids"][new]),
                            **scores,
                        )
                    )
        rows(dst, records)
        seal(marker, [dst], unix=time.time(), code=sha(Path(__file__)))
        markers.append(marker)
        print(
            i + 1, round(time.time() - start, 1), time.strftime("%H:%M:%S"), flush=True
        )
    if len(markers) == FOLDS * REPEAT:
        if not (K / "acquisition.done").exists():
            seal(K / "acquisition.done", markers + [K / "plan.done"], unix=time.time())
        summarize()


if __name__ == "__main__":
    main()
