"""Compare calibration cost for transferring train-fitted GP11 to the known thinner-label split."""

import os
import time
from pathlib import Path

import numpy as np
from bddio import R, check, read, rows, seal, sha, verify, write
from medium_plan import U
from review_blocks import DETECTORS, FOLDS, REPEAT, V, rotation_data, slices
from review_gp import infer, iso, regress
from review_inputs import load
from review_plan import SEEDS, SIZES, THRESHOLD
from role_gp import estimate

Y = R / "19_transfer"
SPEC = dict(
    scope="Sensitivity following study 13, same previously inspected validation images, not a new test. No perception training. Reuse frozen source GP11 fitted to train-split BDD and quantify effort to update IoU estimates on val.",
    protocol="Study 15 grouped layouts and shared target label orders. Source score from the same detector and seed. Prior training already cost 1400 source draws and is not counted as free. New target labels include empty pairs.",
    sizes=[0, *SIZES],
    arms="Unchanged source, scalar median residual offset, nonnegative affine correction, GP of residuals, target-only GP11 and target isotonic confidence. Use fixed 11 GP kernel. Residuals mapped from [-1,1] into [0,1] before standardization. Clamp final quality estimates [0,1].",
    outcomes="MAE, bias and RMSE on defined frames; capture at exact 20% global review; additionally absolute IoU alarm using estimate<0.25. Raw source shown once. Threshold alarm is only a single-frame diagnostic with unconstrained size.",
    goal="How much of the direct GP refit error reduction is possible with a scalar calibration? Never compare this validation calibration against a claim of no labels. No parameter selection.",
)


def design():
    Y.mkdir(exist_ok=True)
    (Y / "rotations").mkdir(exist_ok=True)
    if (Y / "plan.done").exists():
        verify(Y / "plan.done")
        check(read(Y / "design.json") == SPEC, "changed design")
        return
    verify(U / "train.done")
    verify(V / "plan.done")
    write(Y / "design.json", SPEC)
    seal(
        Y / "plan.done",
        [Y / "design.json", V / "plan.done", U / "train.done"],
        unix=time.time(),
    )


def transfer(x, y, prior, xv, base):
    mask = np.isfinite(y)
    good = y[mask]
    u = prior[mask]
    out = {}
    out["offset"] = base + np.median(good - u)
    slope = max(
        0.0, np.mean((u - u.mean()) * (good - good.mean())) / max(1.0e-12, np.var(u))
    )
    out["affine"] = slope * (base - u.mean()) + good.mean()
    f = iso(x, y)
    out["isotonic"] = np.interp(xv[:, 4], f["xs"], f["ys"])
    temp, _ = estimate(x[mask, :11], (good - u + 1.0) * 0.5)
    out["residual_gp"] = base + 2 * infer(temp, xv) - 1.0
    out["target_gp"] = infer(regress(x, y, 11), xv)
    return {k: v.clip(0.0, 1.0) for k, v in out.items()}


def measure(y, score, ids):
    check(np.isfinite(score).all() and score.min() >= 0 and score.max() <= 1, "quality")
    error = score - y
    low = y < THRESHOLD
    k = len(ids) // 5
    ix = np.lexsort((ids, score))[:k]
    alarm = score < THRESHOLD
    hits = (alarm & low).sum()
    return dict(
        defined=np.isfinite(y).sum(),
        mae=np.nanmean(abs(error)),
        bias=np.nanmean(error),
        rmse=np.sqrt(np.nanmean(error**2)),
        precision=low[ix].mean(),
        recall=low[ix].sum() / low.sum(),
        alert_share=alarm.mean(),
        alert_recall=hits / low.sum(),
        alert_precision=hits / float(alarm.sum()) if alarm.any() else np.nan,
    )


def run():
    design()
    z, data = rotation_data()
    sources = {m: load(U / f"train_{m}_scores.npz") for m in DETECTORS}
    for f in sources.values():
        np.testing.assert_array_equal(f["ids"], z["ids"])
    start = time.time()
    markers = []
    for i in range(REPEAT * FOLDS):
        file = Y / "rotations" / f"{i:03d}.csv"
        marker = file.with_suffix(".done")
        if marker.exists():
            check(verify(marker)["code"] == sha(Path(__file__)), "program drift")
            markers.append(marker)
            continue
        if time.time() > float(os.environ.get("BDD_TRANSFER_END", "inf")):
            break
        tr, ev = slices(z, i // FOLDS, i % FOLDS)
        records = []
        for s in SEEDS:
            sequence = tr[np.random.default_rng(s).permutation(len(tr))[: max(SIZES)]]
            for m in DETECTORS:
                x, y = data[m]
                source = sources[m][f"gp_{s}"]
                all_scores = {(0, "source"): source[ev]}
                for n in SIZES:
                    t = sequence[:n]
                    scores = transfer(x[t], y[t], source[t], x[ev], source[ev])
                    for name, cost in scores.items():
                        all_scores[n, name] = cost
                for (n, name), cost in all_scores.items():
                    records.append(
                        dict(
                            detector=m,
                            seed=s,
                            target_labels=n,
                            method=name,
                            **measure(y[ev], cost, z["ids"][ev]),
                        )
                    )
        rows(file, records)
        seal(marker, [file], unix=time.time(), code=sha(Path(__file__)))
        markers.append(marker)
        print(
            i + 1, round(time.time() - start, 1), time.strftime("%H:%M:%S"), flush=True
        )
    if len(markers) == REPEAT * FOLDS and not (Y / "transfer.done").exists():
        seal(Y / "transfer.done", markers + [Y / "plan.done"], unix=time.time())


if __name__ == "__main__":
    run()
