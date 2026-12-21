"""Exact Matérn-3/2 posterior means with optional training-only group length scales."""

import numpy as np
from bddio import check
from scipy.linalg import cho_solve, cholesky
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

NOISE = 0.05
WIDTH = 2.8


def kernel(a, b):
    r = cdist(a, b, metric="euclidean") * np.sqrt(3)
    e = np.exp(-r)
    return (1 + r) * e, e


def factor(X, y):
    K, e = kernel(X, X)
    K.flat[:: len(K) + 1] += NOISE
    L = cholesky(K, lower=True, overwrite_a=True, check_finite=False)
    alpha = cho_solve((L, True), y, check_finite=False)
    return L, alpha, e


def objective(theta, z, y, groups):
    """Negative log posterior omitting constants, Gaussian prior on log ratios."""
    x = z * np.exp(-theta[groups])
    L, alpha, e = factor(x, y)
    value = 0.5 * (y @ alpha + theta @ theta) + np.log(L.diagonal()).sum()
    inv = cho_solve((L, True), np.eye(len(z)), check_finite=False)
    # dK/dlog(length_j) = 3 exp(-r) (x_ij - x_kj)^2, x already scaled.
    # Sum these pair differences without materializing n x n x d.
    w = (inv - np.outer(alpha, alpha)) * e
    grad = 3 * np.sum(x * (x * w.sum(axis=1)[:, None] - w @ x), axis=0)
    return value, np.bincount(groups, weights=grad, minlength=len(theta)) + theta


def estimate(x, y, group_ids=None):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    check(
        x.ndim == 2
        and y.shape == (len(x),)
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "invalid input",
    )
    check(y.min() >= 0 and y.max() <= 1 and y.std() > 0, "bad target")
    keep = np.flatnonzero(x.var(0) > 0)
    mean, std = x[:, keep].mean(0), x[:, keep].std(0)
    scale = WIDTH * np.sqrt(len(keep))
    z = (x[:, keep] - mean) / std / scale
    v = (y - y.mean()) / y.std()
    ratios = np.ones(len(keep))
    info = dict(iterations=0, success=True, message="fixed", bound_hits=0)
    if group_ids is not None:
        _, groups = np.unique(np.asarray(group_ids)[keep], return_inverse=True)
        pars = np.zeros(groups.max() + 1)
        limit = np.log(10)
        res = minimize(
            objective,
            pars,
            args=(z, v, groups),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-limit, limit)] * len(pars),
            options={"maxiter": 80, "ftol": 1e-9},
        )
        ratios = np.exp(res.x[groups])
        info = dict(
            iterations=int(res.nit),
            success=bool(res.success),
            message=str(res.message),
            objective=float(res.fun),
            bound_hits=int((abs(res.x) >= limit - 1e-6).sum()),
        )
    xtrain = z / ratios
    _, alpha, _ = factor(xtrain, v)
    fit = dict(
        keep=keep,
        mean=mean,
        std=std,
        length=ratios * scale,
        xtrain=xtrain,
        alpha=alpha,
        y_mean=y.mean(),
        y_std=y.std(),
    )
    return fit, info


def predict(fit, x):
    z = (
        (np.asarray(x, dtype=float)[:, fit["keep"]] - fit["mean"])
        / fit["std"]
        / fit["length"]
    )
    mu = np.empty(len(x))
    for start in range(0, len(z), 256):
        k, _ = kernel(z[start : start + 256], fit["xtrain"])
        mu[start : start + len(k)] = k @ fit["alpha"]
    return np.clip(mu * fit["y_std"] + fit["y_mean"], 0, 1)
