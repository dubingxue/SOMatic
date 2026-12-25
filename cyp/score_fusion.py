"""Residue and pocket fusion for a pair of enzymes excluded from training."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

import scalehalf as sm

# Loss weights for both sources, the residue block only and the pocket block only.
OBJECTIVES = {
    "joint": (1.0, 0.0, 0.0),
    "balanced": (1 / 3,) * 3,
    "independent": (0.0, 0.5, 0.5),
}


def adaptive(residue, pocket):
    """Fuse two vectors of site contrasts for a single enzyme pair.

    Use all atom classes to estimate agreement. Reversing the pair reverses
    the fused profile and leaves the weight unchanged.
    """
    u = residue - np.mean(residue)
    v = pocket - np.mean(pocket)
    norm = np.linalg.norm(u) * np.linalg.norm(v)
    cosine = np.clip(np.dot(u, v) / norm, -1.0, 1.0) if norm > 1e-12 else 0.0
    q = max(0.0, cosine)
    return (residue + q * pocket) / (1.0 + q)


def design(p, prot):
    """Centre and scale each feature block on the training enzymes alone."""
    k = p["keep"]
    keys, _ = sm.geometry(tuple(k), prot[1])
    mask = prot[2]
    avg = (keys * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
    phi, _ = sm.pocket_basis(k, prot[0])

    def std(x):
        x = x - x[k].mean(0)
        scale = np.sqrt(2 * np.mean((x[k] ** 2).sum(1)))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Degenerate enzyme feature block")
        return x / scale

    return std(avg), std(phi)


def fit(p, H, objective="joint", reg=0.005):
    """Fit the two bilinear terms and return enzyme-by-atom-feature coefficients."""
    weights = OBJECTIVES[objective]
    # Collapse identical oriented contrasts and sum their training weights.
    residue, pocket = H
    x, v, w = p["x"], p["v"], sm.weights(p)[0]
    v, rev = np.unique(v, axis=0, return_inverse=True)
    w = np.bincount(rev.ravel(), weights=w)
    i, j, e, f = v.T
    D = x[i] - x[j]
    el = residue[e] - residue[f]
    ep = pocket[e] - pocket[f]
    a, b, c = weights

    def obj(flat):
        W = flat.reshape(x.shape[1], -1)
        t = D @ W
        u, v = np.split(t, [el.shape[1]], axis=1)
        l = (u * el).sum(1)
        r = (v * ep).sum(1)
        joint = l + r
        risk = w @ (
            a * np.logaddexp(0, -joint) + b * np.logaddexp(0, -l) + c * np.logaddexp(0, -r)
        )
        g = -w * a * expit(-joint)
        gl = g - w * b * expit(-l)
        gp = g - w * c * expit(-r)
        grad = D.T @ np.column_stack([gl[:, None] * el, gp[:, None] * ep])
        return risk + 0.5 * reg * (flat @ flat), grad.ravel() + reg * flat

    res = minimize(
        obj,
        np.zeros(x.shape[1] * (residue.shape[1] + pocket.shape[1])),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=100, gtol=1.0e-6, ftol=1.0e-11),
    )
    if not res.success:
        raise RuntimeError(res.message)
    U, V = np.split(res.x.reshape(x.shape[1], -1), [residue.shape[1]], axis=1)
    return residue @ U.T, pocket @ V.T


def predict(p, coefficients, g, inputs="both"):
    """Score all classes. Omit a missing block without rescaling the other."""
    residue, pocket = coefficients
    x = sm.embed(g["x"], p["mu"], p["sd"])
    if inputs == "residue":
        return residue @ x.T
    if inputs == "pocket":
        return pocket @ x.T
    if inputs == "both":
        return (residue + pocket) @ x.T
    raise ValueError("Expected both, residue or pocket")
