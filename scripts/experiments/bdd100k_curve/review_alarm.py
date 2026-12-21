"""Pointwise, pre-calibrated decisions, without ranking future examples or using their tags."""

import os
import time
from pathlib import Path

import numpy as np
from bddio import R, check, read, rows, save, seal, sha, verify, write
from medium_rank import overlap
from review_blocks import DETECTORS, FOLDS, REPEAT, V, rotation_data, slices
from review_gp import infer, regress
from review_guard import floor_score
from review_inputs import case_data, load
from review_plan import CASES, SEEDS, THRESHOLD, Q
from role_gp import NOISE

Z = R / "20_alarms"
NAMES = (
    "confidence",
    "gp11",
    "gp11_lcb",
    "gp11_tail",
    "gp18_event",
    "gp11_mass",
    "confidence_mass",
    "gp18_mass",
    "raw_025",
)
SPEC = dict(
    study="Offline simulation of pre-fixed single-photo decisions, not a driving monitor or clip test.",
    protocol="Use previously studied 14_review photos and 15_reliability val assignment schedule. 1000 labeled calibration images to fit, then 400 additional RGBs without labels for the 20th percentile. No test photos used to fit, calculate cutoff or control volume. Use stable hash ties. Actual number selected can depart from 20%.",
    methods=list(NAMES),
    units="Low if measured strict binary IoU<0.25. Both empty not low. Absolute raw_025 checks GP11 estimate<0.25 and ignores rate calibration.",
    uncertainty="LCB = mean - latent standard deviation. Tail rank = (mean - .25) / predictive sd incl observation noise. This is a Gaussian score, not a verified probability. Compare with unadjusted GP11 at the same calibration size.",
    guard="Use mass rule on the 1000 labeled training photos only. Retained empty predictions get first priority, rejected blanks last. Use preceding 400 for all cutoffs. No real-time frame history or actual triggers.",
    robustness="The same image may be evaluated repeatedly. Distinguish threshold transfer variation from statistical confidence. Day and night rates are measured after fixing global decisions.",
)


def design():
    Z.mkdir(exist_ok=True)
    (Z / "rotations").mkdir(exist_ok=True)
    if (Z / "plan.done").exists():
        verify(Z / "plan.done")
        check(read(Z / "design.json") == SPEC, "protocol changed")
        return
    verify(V / "plan.done")
    verify(Q / "verify.done")
    write(Z / "design.json", SPEC)
    seal(
        Z / "plan.done",
        [Z / "design.json", V / "plan.done", Q / "verify.done"],
        unix=time.time(),
    )


def cutoff(score, tie, n):
    ref = np.lexsort((tie[:n], score[:n]))[n // 5 - 1]
    choice = (score < score[ref]) | ((score == score[ref]) & (tie <= tie[ref]))
    check(choice[:n].sum() == n // 5, "threshold")
    return choice[n:], (score[ref], tie[ref])


def trigger(x, t, c, q, tie):
    n = len(c)
    probe = np.concatenate([c, q])
    g = regress(x, t, 11)
    mu, sd = infer(g, probe, sd=True)
    mu = mu.clip(0, 1)
    gp = regress(x, (t < THRESHOLD).astype(float), 18)
    score = dict(
        confidence=probe[:, 4],
        gp11=mu,
        gp11_lcb=mu - sd,
        gp11_tail=(mu - THRESHOLD) / np.sqrt(sd**2 + NOISE * g["y_std"] ** 2),
        gp18_event=-infer(gp, probe),
    )
    mass = floor_score(x[(x[:, 11] == 0) & np.isfinite(t), 12])
    empty = probe[:, 11] == 0
    protect = empty & (probe[:, 12] >= mass)
    # Three priority tiers. atan is strictly increasing into (-pi/2,pi/2).
    for k, src in [
        ("confidence_mass", "confidence"),
        ("gp11_mass", "gp11"),
        ("gp18_mass", "gp18_event"),
    ]:
        score[k] = np.arctan(score[src]) + np.where(protect, -4, np.where(empty, 4, 0))
    alarms, settings = {}, {}
    for k, v in score.items():
        alarms[k], settings[k] = cutoff(v, tie, n)
    alarms["raw_025"] = mu[n:] < THRESHOLD
    settings["raw_025"] = (THRESHOLD, 0)
    check(set(alarms) == set(NAMES), "missing")
    return alarms, settings, mass


def summary(y, empty, flags, day):
    low = y < THRESHOLD
    miss = empty & low
    for name, f in flags.items():
        h = (low & f).sum()
        yield dict(
            method=name,
            n=len(y),
            selected=f.sum(),
            hits=h,
            share=f.mean(),
            absolute_gap=abs(f.mean() - 0.20),
            precision=h / max(f.sum(), 1),
            recall=h / low.sum(),
            full_recall=(miss & f).sum() / miss.sum(),
            blank=(np.isnan(y) & f).sum(),
            day_share=f[day == "daytime"].mean(),
            night_share=f[day == "night"].mean(),
        )


def tie_hash(ids):
    from hashlib import sha256

    return np.array(
        [int(sha256(str(v).encode()).hexdigest()[:16], 16) for v in ids], np.uint64
    )


def fixed():
    if (Z / "fixed.done").exists():
        verify(Z / "fixed.done")
        return
    out = []
    paths = []
    for case in CASES:
        ids, x, t, test, q = case_data(case)
        truth = load(Q / f"{case}_truth.npz")
        np.testing.assert_array_equal(test, truth["ids"])
        for s in SEEDS:
            p = np.random.default_rng(s).permutation(len(x))[:1400]
            tr, ca = p[:1000], p[1000:]
            h = tie_hash(np.r_[ids[ca], test])
            flags, cuts, mass = trigger(x[tr], t[tr], x[ca], q, h)
            f = Z / f"{case}_{s}.npz"
            save(f, fit_ids=ids[tr], cut_ids=ids[ca], ids=test, **flags)
            paths.append(f)
            for row in summary(
                overlap(truth["t"]), q[:, 11] == 0, flags, truth["timeofday"]
            ):
                thr, tie = cuts[row["method"]]
                out.append(
                    dict(case=case, seed=s, threshold=thr, tie=tie, mass=mass, **row)
                )
    rows(Z / "fixed.csv", out)
    seal(Z / "fixed.done", paths + [Z / "fixed.csv", Z / "plan.done"], unix=time.time())


def run():
    design()
    fixed()
    from review_shift import environments

    z, data = rotation_data()
    attr = environments(z["ids"])
    day = np.where(attr["day"], "daytime", np.where(attr["night"], "night", "unknown"))
    h = tie_hash(z["ids"])
    markers = []
    start = time.time()
    for i in range(REPEAT * FOLDS):
        file = Z / "rotations" / f"{i:03d}.csv"
        marker = file.with_suffix(".done")
        if marker.exists():
            check(verify(marker)["code"] == sha(Path(__file__)), "source drift")
            markers.append(marker)
            continue
        if time.time() > float(os.environ.get("BDD_ALARM_END", "inf")):
            break
        tr, ev = slices(z, i // FOLDS, i % FOLDS)
        records = []
        for s in SEEDS:
            p = tr[np.random.default_rng(s).permutation(len(tr))[:1400]]
            train, cut = p[:1000], p[1000:]
            for m in DETECTORS:
                x, y = data[m]
                flags, cuts, mass = trigger(
                    x[train], y[train], x[cut], x[ev], np.r_[h[cut], h[ev]]
                )
                records.extend(
                    dict(detector=m, seed=s, **row)
                    for row in summary(y[ev], x[ev, 11] == 0, flags, day[ev])
                )
        rows(file, records)
        seal(marker, [file], unix=time.time(), code=sha(Path(__file__)))
        markers.append(marker)
        print(
            i + 1, round(time.time() - start, 1), time.strftime("%H:%M:%S"), flush=True
        )
    if len(markers) == REPEAT * FOLDS and not (Z / "alarm.done").exists():
        seal(Z / "alarm.done", markers + [Z / "fixed.done"], unix=time.time())


if __name__ == "__main__":
    run()
