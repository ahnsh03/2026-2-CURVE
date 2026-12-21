"""Regress IoU or review utility. Ranks always descend in review priority."""

import numpy as np
from bddio import check
from review_plan import THRESHOLD
from role_gp import NOISE, estimate, kernel
from scipy.linalg import cholesky, solve_triangular
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def regress(x, y, nd):
    valid = np.flatnonzero(np.isfinite(y))
    check(len(valid) >= 5, "insufficient numeric targets")
    model, _ = estimate(x[valid, :nd], y[valid])
    model["valid"] = valid
    return model


def infer(model, x, sd=False):
    v = (x[:, model["keep"]] - model["mean"]) / model["std"] / model["length"]
    z = model["xtrain"]
    if sd:
        a, _ = kernel(z, z)
        a.flat[:: len(z) + 1] += NOISE
        L = cholesky(a, lower=True, overwrite_a=True, check_finite=False)
    mu, dev = [], []
    for start in range(0, len(v), 512):
        k, _ = kernel(v[start : start + 512], z)
        mu.append(k @ model["alpha"] * model["y_std"] + model["y_mean"])
        if sd:
            tmp = solve_triangular(L, k.T, lower=True, check_finite=False)
            var = 1.0 - np.einsum("ij,ij->j", tmp, tmp)
            check(var.min() >= -1e-8, "negative variance")
            dev.append(np.sqrt(np.clip(var, 0, 1)) * model["y_std"])
    if sd:
        return np.concatenate(mu), np.concatenate(dev)
    return np.concatenate(mu)


def iso(x, y):
    ok = np.isfinite(y)
    reg = IsotonicRegression(out_of_bounds="clip").fit(x[ok, 4], y[ok])
    return dict(xs=reg.X_thresholds_, ys=reg.y_thresholds_)


def fit_all(x, y):
    event = (y < THRESHOLD).astype(float)
    out = {"isotonic": iso(x, y)}
    for nd in (11, 18, 24):
        out[f"gp{nd}_event"] = regress(x, event, nd)
        if nd != 18:
            out[f"gp{nd}"] = regress(x, y, nd)
    standard = StandardScaler()
    logit = LogisticRegression(C=1.0, max_iter=500).fit(
        standard.fit_transform(x[:, :18]), event
    )
    check(logit.n_iter_[0] < 500, "logit not converged")
    out["logit18"] = dict(
        mean=standard.mean_,
        scale=standard.scale_,
        beta=logit.coef_[0],
        intercept=logit.intercept_[0],
    )
    return out


def direct(x):
    return dict(
        confidence=x[:, 4], entropy=-x[:, 17], stability=x[:, 18:20].mean(axis=1)
    )


def calculate(fits, xv):
    scores = {}
    for name, f in fits.items():
        if name == "isotonic":
            scores[name] = np.interp(xv[:, 4], f["xs"], f["ys"])
        elif name == "logit18":
            scores[name] = -(
                (xv[:, :18] - f["mean"]) / f["scale"] @ f["beta"] + f["intercept"]
            )
        elif name.endswith("_event"):
            # Highest utility first. Do not clip tied out-of-range regression scores.
            scores[name] = -infer(f, xv)
        elif name == "gp11":
            mu, sd = infer(f, xv, sd=True)
            scores[name] = np.clip(mu, 0, 1)
            scores["gp11_lcb"] = scores[name] - sd
            scores["latent_sd"] = sd
        else:
            scores[name] = np.clip(infer(f, xv), 0, 1)
    return scores
