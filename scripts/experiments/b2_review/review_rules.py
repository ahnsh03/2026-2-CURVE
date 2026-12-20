"""Fixed-budget screening and streaming thresholds. No candidate labels."""

import numpy as np

WEIGHTS = {
    "all": (1, 0.25, 0.5),
    "near_off": (1, 0, 0.5),
    "near_far": (1, 0.25, 0),
    "far_off": (0, 0.25, 0.5),
    "near": (1, 0, 0),
    "far": (0, 0.25, 0),
    "off": (0, 0, 0.5),
}
BUDGETS = (750, 3000)
SEED = 8140


def percentiles(mean, reference, w):
    ref = np.sort(reference[:, 1:] @ w)
    raw = mean[:, 1:] @ w
    return (ref.searchsorted(raw, "left") + ref.searchsorted(raw, "right")) / (
        2 * len(ref)
    )


def order(ids, mean, ref, weights, cut=None, offset=0):
    rank = percentiles(mean, ref, weights)
    if cut is None:
        return np.lexsort((ids, -rank)), rank
    margin = mean[:, 0].clip(0, 1) - offset - cut
    keep = margin < 0
    return np.lexsort((ids, np.where(keep, -rank, margin), ~keep)), np.where(
        keep, rank, 0
    )


def information(cov, noise):
    return 0.5 * np.log1p(cov[:, 0, 0].clip(min=0) / noise)


def entry_exit(scores):
    entry = float(np.quantile(scores, 0.8, method="higher"))
    if not 0 < entry <= 1:
        raise ValueError("calibration has insufficient positive scores")
    return entry, 0.9 * entry


def plans(p, ref, noise):
    ids, m, cov, cut = (p[k] for k in ("ids", "mean", "cov", "cut"))
    sd = cov[:, 0, 0].clip(min=0) ** 0.5
    info = information(cov, noise)
    rng = np.random.default_rng(SEED)
    orders = {
        "random": rng.permutation(len(ids)),
        "iou": np.lexsort((ids, m[:, 0].clip(0, 1))),
    }
    for name, w in WEIGHTS.items():
        orders["rank_" + name] = order(ids, m, ref, w)[0]
        orders["gate_" + name] = order(ids, m, ref, w, cut)[0]
    w = WEIGHTS["all"]
    orders["gate_fixed70"] = order(ids, m, ref, w, 0.7)[0]
    orders["gate_lcb"] = order(ids, m, ref, w, cut, sd)[0]
    explore = {"info": np.lexsort((ids, -info)), "random": rng.permutation(len(ids))}
    result = {}
    for n in BUDGETS:
        for k, o in orders.items():
            result[f"{n}_{k}"] = o[:n]
        for k in ("rank_near_off", "gate_all"):
            base = orders[k][:n]
            for mode, extra in explore.items():
                supplement = extra[~np.isin(extra, base)][: n // 10]
                result[f"{n}_{k}_swap_{mode}"] = np.r_[base[: n - n // 10], supplement]
    return result
