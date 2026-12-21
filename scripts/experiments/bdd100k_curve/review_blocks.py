"""Repeat the same calibration choices on grouped rotations of previously used BDD val.
This measures sensitivity to calibration photos, not additional independent driving data.
"""

import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from bddio import (
    D,
    R,
    check,
    digest,
    read,
    readrows,
    rows,
    save,
    seal,
    sha,
    verify,
    write,
)
from medium_plan import U
from medium_rank import overlap
from review_gp import calculate, direct, fit_all, infer, regress
from review_inputs import load
from review_labels import acquire, curve
from review_plan import SEEDS, SIZES, THRESHOLD, Q

V = R / "15_reliability"
REPEAT = 20
FOLDS = 5
DETECTORS = ("public", "b0")
DEVICES = "ID prefix is only a conservative blocking proxy. Not a session or camera ID."
SPEC = dict(
    purpose="Sensitivity to the composition, size and choice of a calibration set. Previously inspected official validation data only.",
    grouping=DEVICES
    + " Keep identical JPEG SHA values together too. Split 10000 into five equally sized groups without consulting annotations or classifier output. Exact duplicate rows cannot both enter calibration.",
    schedule="Rotate one fold for calibration and use remaining four folds as eval, 20 independently shuffled balanced assignments. 3 matched draws per fold. Each test ranking selects 20%. Never interpret repetitions as independent images.",
    first_seed=20261230,
    layouts=REPEAT,
    folds=FOLDS,
    seeds=list(SEEDS),
    models=list(DETECTORS),
    sizes=list(SIZES),
    main="Repeat 14_review ranking contrasts at 1400. Describe paired median, central 90% range and fraction positive across calibration changes, not a confidence interval.",
    budget="Same uniform first 50. Grow to 1400 either randomly or by latent GP11 variance with rank-one conditioning and fixed initial feature scaling. No evaluation outcome controls training. At every size measure IoU MAE, precision and recall under GP11, monotone confidence or direct GP18 event scoring.",
    uncertainty="1000 train + 400 reserved from random draw, split conformal absolute vs GP latent-sd scaled and total-sd scaled residuals at 90%. Evaluate on defined IoUs only. No claim of distribution-free session guarantees.",
    timing="Stop only between complete matched rotation pairs if Korean 12:40 reached; retain all completed comparisons. Original studies unaffected.",
)


def groups(table):
    by_sha = {}
    parent = {}

    def root(a):
        parent.setdefault(a, a)
        while a != parent[a]:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for row in table:
        a = row["id"].split("-")[0]
        b = by_sha.setdefault(row["sha256"], a)
        parent[root(a)] = root(b)
    return np.array([root(r["id"].split("-")[0]) for r in table])


def assign(table):
    labels = groups(table)
    parts = defaultdict(list)
    for i, k in enumerate(labels):
        parts[k].append(i)
    parts = list(parts.values())
    layout = np.empty((REPEAT, len(table)), np.uint8)
    for r in range(REPEAT):
        rng = np.random.default_rng(SPEC["first_seed"] + r)
        counts = np.zeros(FOLDS, int)
        # Largest groups first. Random ties, balanced total image count.
        for j in sorted(rng.permutation(len(parts)), key=lambda j: -len(parts[j])):
            dest = rng.choice(np.flatnonzero(counts == counts.min()))
            layout[r, parts[j]] = dest
            counts[dest] += len(parts[j])
        check(np.all(counts == 2000), "unbalanced calibration folds")
    return labels, layout


def design():
    V.mkdir(exist_ok=True)
    (V / "rotations").mkdir(exist_ok=True)
    if (V / "plan.done").exists():
        verify(V / "plan.done")
        check(read(V / "design.json") == SPEC, "changed block protocol")
        return
    verify(Q / "val_inputs.done")
    verify(U / "truth.done")
    table = readrows(D / "val.csv")
    prefix, index = assign(table)
    save(
        V / "layouts.npz",
        ids=np.array([r["id"] for r in table]),
        prefix=prefix,
        fold=index,
        hashes=np.array([r["sha256"] for r in table]),
    )
    write(V / "design.json", SPEC)
    seal(
        V / "plan.done",
        [
            V / "design.json",
            V / "layouts.npz",
            Q / "plan.done",
            Q / "val_inputs.done",
            U / "truth.done",
        ],
        unix=time.time(),
    )


def slices(z, r, f):
    part = z["fold"][r] == f
    i = np.flatnonzero(part)
    _, pos = np.unique(z["hashes"][part], return_index=True)
    tr = i[np.sort(pos)]
    ev = np.flatnonzero(~part)
    for name in ("ids", "prefix", "hashes"):
        check(not set(z[name][tr]).intersection(z[name][ev]), "group leak")
    check(len(ev) == 8000 and len(tr) >= 1400, "size")
    return tr, ev


def rotation_data():
    design()
    z = load(V / "layouts.npz")
    features = load(Q / "val_inputs.npz")
    truth = load(U / "truth.npz")
    for v in (features, truth):
        np.testing.assert_array_equal(v["ids"], z["ids"])
    return z, {m: (features["x_" + m], overlap(truth[m])) for m in DETECTORS}


def quantile(a):
    n = len(a)
    k = min(int(np.ceil(0.9 * (n + 1))), n)
    return np.partition(a, k - 1)[k - 1]


def interval_scores(x, y, xv, pick):
    tr, hold = pick[:1000], pick[1000:1400]
    cal = hold[np.isfinite(y[hold])]
    fit = regress(x[tr], y[tr], 11)
    mu, sd = infer(fit, np.concatenate([x[cal], xv]), sd=True)
    mu = mu.clip(0, 1)
    # noise variance in standardized targets
    from role_gp import NOISE

    total = np.sqrt(sd**2 + NOISE * fit["y_std"] ** 2)
    result = {}
    for name, den in [
        ("absolute", np.ones_like(mu)),
        ("latent", np.maximum(sd, 1e-9)),
        ("predictive", total),
    ]:
        d = len(cal)
        tau = quantile(np.abs(y[cal] - mu[:d]) / den[:d])
        result[name] = (mu[d:], tau * den[d:], len(cal))
    return result


def interval_report(yv, interval):
    ok = np.isfinite(yv)
    for name, (mu, w, n) in interval.items():
        lo = np.maximum(mu - w, 0)
        hi = np.minimum(mu + w, 1)
        covered = (yv >= lo) & (yv <= hi)
        yield dict(
            method=name,
            calibration_defined=n,
            test_defined=ok.sum(),
            coverage=covered[ok].mean(),
            width=(hi - lo)[ok].mean(),
            low_coverage=covered[yv < THRESHOLD].mean(),
        )


def evaluate(cost, yv, ids, quality):
    b = len(ids) // 5
    ix = np.lexsort((ids, cost))[:b]
    low = yv < THRESHOLD
    hits = low[ix].sum()
    return dict(
        precision=hits / b,
        recall=hits / low.sum(),
        hits=hits,
        low=low.sum(),
        empty=np.isnan(yv[ix]).sum(),
        mae=np.nanmean(abs(cost - yv)) if quality else np.nan,
        selected_idx_digest=digest(ix.astype("<i4").tobytes()),
    )


def trial(m, seed, tr, ev, ids, features, y):
    x = features[tr]
    yt = y[tr]
    xv = features[ev]
    choice = np.random.default_rng(seed).permutation(len(x))[:1400]
    fit = fit_all(x[choice], yt[choice])
    scores = calculate(fit, xv)
    del scores["latent_sd"]
    scores.update(direct(xv))
    interval = interval_scores(x, yt, xv, choice)
    # Acquisition depends only on the calibration features and first 50 indices.
    active = acquire(x, seed)
    output = {}
    for rule, ix in [("random", choice), ("variance", active)]:
        for size in SIZES:
            if rule == "random" and size == 1400:
                results = scores
            elif rule == "variance" and size == 50:
                results = {
                    k: output[("random", 50, k)]
                    for k in ("gp11", "gp18_event", "isotonic")
                }
            else:
                sample = ix[:size]
                results = curve(x[sample], yt[sample], xv)
            for name, cost in results.items():
                output[(rule, size, name)] = cost
    # Adjudicate after computing every ranking for this split and draw.
    yy = y[ev]
    records = []
    for (rule, size, name), cost in output.items():
        check(len(cost) == len(ev) and np.isfinite(cost).all(), "bad cost")
        records.append(
            dict(
                detector=m,
                seed=seed,
                acquisition=rule,
                labels=size,
                method=name,
                **evaluate(cost, yy, ids[ev], name in ("gp11", "gp24", "isotonic")),
            )
        )
    uncertainty = [
        dict(detector=m, seed=seed, **v) for v in interval_report(yy, interval)
    ]
    return records, uncertainty, (tr[choice], tr[active])


def run():
    z, inputs = rotation_data()
    print("blocks", len(np.unique(z["prefix"])), "planned", REPEAT * FOLDS, flush=True)
    roots = []
    for i in range(REPEAT * FOLDS):
        r, f = divmod(i, FOLDS)
        p = V / "rotations" / f"{i:03d}"
        marker = p.with_suffix(".done")
        if marker.exists():
            check(verify(marker)["code"] == sha(Path(__file__)), "changed source")
            roots.append(marker)
            continue
        end = float(os.environ.get("BDD_BLOCKS_END", "inf"))
        if time.time() >= end:
            print("time cap", i, flush=True)
            break
        start = time.time()
        tr, ev = slices(z, r, f)
        out, interval, ix = [], [], {}
        for m in DETECTORS:
            for s in SEEDS:
                a, b, (rnd, act) = trial(m, s, tr, ev, z["ids"], *inputs[m])
                ix[m + str(s) + "_rnd"] = rnd
                ix[m + str(s) + "_act"] = act
                out.extend(a)
                interval.extend(b)
        save(p.with_suffix(".npz"), **ix)
        rows(p.with_suffix(".csv"), out)
        rows(p.with_suffix(".interval"), interval)
        seal(
            marker,
            [p.with_suffix(e) for e in (".npz", ".csv", ".interval")],
            seconds=time.time() - start,
            unix=time.time(),
            code=sha(Path(__file__)),
        )
        roots.append(marker)
        print(
            i + 1, round(time.time() - start, 2), time.strftime("%H:%M:%S"), flush=True
        )
    if len(roots) == REPEAT * FOLDS and not (V / "blocks.done").exists():
        seal(V / "blocks.done", roots + [V / "plan.done"], unix=time.time())


if __name__ == "__main__":
    run()
