"""Kernel regression and training-only molecular target correction.

Rows represent patients. Only train-by-train RNA similarities are accepted.
The stored test operator depends on images, training data and the fitted penalty.
"""

from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve

PENALTIES = np.array([0.005, 0.03, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0])


def normalize(train, cross=None):
    """Center on the training set and set training mean diagonal to one."""
    m = train.mean(0)
    grand = m.mean()
    scale = max(train.diagonal().mean() - grand, 1.0e-12)
    g = (train - m - m[:, None] + grand) / scale
    if cross is None:
        return g
    return g, (cross - m - cross.mean(1, keepdims=True) + grand) / scale


def submatrix(kernel, a, b):
    return normalize(kernel[np.ix_(a, a)].astype(float), kernel[np.ix_(b, a)].astype(float))


def combine(*views):
    """Equal weight after separate normalizations."""
    return tuple(sum(xs) / len(xs) for xs in zip(*views))


def rbf(view, gamma):
    """Expects uncentered kernel distances in a full Gram block."""
    v = view.diagonal()
    return np.exp(-gamma * (v[:, None] + v - 2 * view).clip(0))


def train_targets(y):
    mu = np.mean(y, axis=0)
    scale = np.maximum(np.std(y, axis=0), 1.0e-12)
    return (y - mu) / scale, mu, scale


@dataclass
class Fit:
    q: np.ndarray
    h: np.ndarray
    ridge: float
    cv_loss: float

    def deletion(self, groups=None):
        """Linear weights after deleting each patient or each whole group.

        Penalty and training scale are fixed. Refit the unpenalized intercept.
        """
        q = self.q
        if groups is None:
            w = -q / q.diagonal()[:, None]
            np.fill_diagonal(w, 0.0)
            return w
        w = np.zeros_like(q)
        for value in np.unique(groups):
            it = np.flatnonzero(groups == value)
            keep = np.flatnonzero(groups != value)
            w[np.ix_(it, keep)] = -solve(q[np.ix_(it, it)], q[np.ix_(it, keep)], assume_a="pos")
        return w


def fit(view, target, penalties=PENALTIES):
    """Shared ridge penalty from analytic training leave-one-out MSE."""
    g, k = view
    n = len(g)
    d, u = np.linalg.eigh(g)
    d = np.maximum(d, 0.0)
    shrink = d[:, None] / (d[:, None] + penalties)
    denom = (1 - 1 / n - (u * u) @ shrink).clip(1.0e-10)
    y = target - target.mean(0)
    z = u.T @ y
    errors = [np.mean(((y - u @ (s[:, None] * z)) / r[:, None]) ** 2) for s, r in zip(shrink.T, denom.T)]
    best = int(np.argmin(errors))
    lam = float(penalties[best])
    q = (np.eye(n) - 1 / n - (u * shrink[:, best]) @ u.T) / lam
    return Fit(q, k @ q + 1 / n, lam, float(errors[best]))


def stack(y, r, operators, penalty=0.002, anchor=True):
    """Return target table for the fixed image regressor.

    For centered RNA features Z with R=Z Z', minimize mean squared
    deletion residuals for Y + Z W plus penalty * ||W||^2.
    The normal equations are reduced to the number of training patients.
    """
    n = len(y)
    base = y if anchor else np.zeros_like(y)
    system = sum(o.T @ o for o in operators)
    rhs = sum(o.T @ (y - o @ base) for o in operators)
    reg = len(operators) * n * penalty
    return base + solve(r @ system + reg * np.eye(n), r @ rhs)


def projection(s):
    """Average rows at the same tissue source site. Sites need not be consecutive."""
    match = (s[:, None] == s).astype(float)
    return match / match.sum(axis=1, keepdims=True)


def contrast(h, s, scheme=None, frac=0.5):
    """Row weights relative to the remaining donors and their own site averages.

    For each query i the retained donors are D_i. Subtract a uniform distribution
    over D_i, then remove a fraction of each source's average coefficient, evaluated
    on D_i only. The columns of any deleted patient or site remain zero.
    """
    n = len(s)
    same = (s[:, None] == s).astype(float)
    sizes = same.sum(0)
    if scheme is None:
        d = h - 1 / n
        return d - frac * (d @ same) / sizes
    if scheme == "single":
        keep = 1.0 - np.eye(n)
        sizes = (sizes - same).clip(min=1)
    elif scheme == "source":
        keep = 1.0 - same
    else:
        raise ValueError(scheme)
    d = h - keep / keep.sum(1, keepdims=True)
    return d - frac * (d @ same) * keep / sizes


def molecular(f, y, site, r, eta=0.002, frac=0.5, within=0.5, mode="both", anchor=True):
    """Learn a correction on source contrasts. Never pass held-out RNA here.

    The result has one row per query. A base prediction is determined by Y.
    The extra readout uses only the n by n auxiliary TRAINING Gram matrix R,
    and has the same cost at test time as the base image regression.
    """
    n = len(y)
    if r.shape != (n, n) or len(site) != n:
        raise ValueError("Use training rows only for the molecular Gram and sources.")
    I = np.eye(n)
    metric = I - within * projection(site)
    ops = []
    if mode in ("both", "single"):
        ops.append((f.deletion(), "single"))
    if mode in ("both", "source"):
        ops.append((f.deletion(site), "source"))
    if not ops:
        raise ValueError(mode)
    lhs = np.zeros((n, n))
    rhs = np.zeros_like(y)
    for o, key in ops:
        d = contrast(o, site, key, frac)
        A = d.T @ metric
        lhs += A @ d
        rhs += A @ (y - o @ y if anchor else y)
    # Dual form of one ridge problem with a shared coefficient across both deletions.
    delta = solve(r @ lhs + len(ops) * n * eta * I, r @ rhs)
    # Absorb the full-donor operator in the readout prior to inference.
    delta -= frac * projection(site) @ delta
    delta -= delta.mean(0)
    return f.h @ (y + delta if anchor else delta)


def predict(view, y, groups, r):
    """One shot from train-standardized targets to unseen normalized predictions."""
    return molecular(fit(view, y), y, groups, r)


def site_folds(s, k=5):
    """Greedy assignment by descending size, ties in ascending source order."""
    groups, counts = np.unique(s, return_counts=True)
    folds = np.zeros(len(s), int)
    total = np.zeros(k, int)
    for j in np.argsort(-counts, kind="stable"):
        f = total.argmin()
        folds[s == groups[j]] = f + 1
        total[f] += counts[j]
    return folds


def check():
    """Compare analytic deletion with explicit refits on a small artificial example."""
    rng = np.random.default_rng(326)
    x = rng.normal(size=(27, 11))
    x -= x.mean(0)
    k = x @ x.T
    y = rng.normal(size=(27, 5))
    y -= y.mean(0)
    s = np.repeat(np.arange(6), [2, 7, 3, 6, 4, 5])
    f = fit((k, k), y)
    for split in [None, s]:
        op = f.deletion(split)
        grp = np.arange(len(y)) if split is None else split
        for g in np.unique(grp):
            a, b = np.flatnonzero(grp != g), np.flatnonzero(grp == g)
            xc = x[a] - x[a].mean(0)
            z = x[b] - x[a].mean(0)
            coef = solve(xc.T @ xc + f.ridge * np.eye(x.shape[1]), xc.T @ (y[a] - y[a].mean(0)), assume_a="pos")
            np.testing.assert_allclose(op[b] @ y, z @ coef + y[a].mean(0), atol=1.0e-8)
    u = rng.normal(size=(27, 17))
    ops = f.deletion(), f.deletion(s)
    X = np.vstack([o @ u for o in ops])
    residual = np.vstack([y - o @ y for o in ops])
    w0 = solve(X.T @ X + len(X) * 0.002 * np.eye(u.shape[1]), X.T @ residual)
    corrected = stack(y, u @ u.T, ops)
    np.testing.assert_allclose(corrected, y + u @ w0, atol=1e-8)
    B = np.eye(len(s)) - projection(s)
    p = f.h
    for key, o, grp in [("single", ops[0], np.arange(len(s))), ("source", ops[1], s)]:
        v = contrast(o, s, key)
        for i in range(len(s)):
            rows = np.where(grp != grp[i])[0]
            h = o[i, rows]
            centered = u[rows] - u[rows].mean(0)
            within = u[rows] - projection(s[rows]) @ u[rows]
            np.testing.assert_allclose(v[i] @ u, h @ ((centered + within) / 2), atol=1e-9)
            np.testing.assert_allclose(v[i, grp == grp[i]], 0.0, atol=1e-10)
    # Explicit feature-space ridge with four equally weighted blocks.
    features = []
    errors = []
    for key, o in [("single", ops[0]), ("source", ops[1])]:
        d = contrast(o, s, key) @ u
        e = y - o @ y
        features.extend([d, B @ d])
        errors.extend([e, B @ e])
    X = np.vstack(features)
    e = np.vstack(errors)
    w = solve(X.T @ X + len(X) * 0.002 * np.eye(u.shape[1]), X.T @ e)
    y1 = p @ y + contrast(p, s) @ u @ w
    np.testing.assert_allclose(molecular(f, y, s, u @ u.T), y1, atol=1e-8)
    print("Explicit patient/site refits, exclusion of deleted donors and primal regression agree.")


if __name__ == "__main__":
    check()
