"""Nested risk rankings and a matched half-coverage audit.

Scores are costs (lower is preferred). The oracle is constructed in the
evaluation routine only, after all image-only predictions have been assembled.
"""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

from model import normalize, fit, combine, train_targets, predict, rbf
from splits import training


def neighbor_stats(bank, a, b, t, point):
    """Use two neighborhood sizes with the same image representation."""
    dist = 0.0
    for key in ["bag", "adj"]:
        g, c, d = bank.raw(key, a, b)
        scale = max(np.diag(g).mean() - g.mean(), 1.0e-12)
        dist += 0.5 * (np.diag(g) + d[:, None] - 2 * c).clip(min=0.0) / scale
    order = np.argsort(dist, axis=1, kind="stable")
    fields = []
    for n in (10, 30):
        q = order[:, :n]
        z = t[q]
        sim = -np.take_along_axis(dist, q, axis=1).mean(1, keepdims=True)
        fields.extend([z.std(1), abs(z.mean(1) - point), np.broadcast_to(sim, point.shape)])
    return np.stack(fields, -1)


def trees(p, q, aux, aux_test, abs_error, seed):
    """Pooled tree controls with a categorical Hallmark ID and own amplitude."""

    def design(x, items):
        n, h = x.shape
        repeat = lambda v: np.broadcast_to(v[:, None], (n, h))
        simple = np.stack(
            [
                np.broadcast_to(np.arange(h), (n, h)),
                x,
                abs(x),
                x**2,
                repeat(x.mean(1)),
                repeat(x.std(1)),
                repeat(abs(x).mean(1)),
            ],
            axis=-1,
        )
        full = np.concatenate([simple, np.broadcast_to(x[:, None, :], (n, h, h))], axis=-1)
        return (simple, full, np.concatenate([full, items], axis=-1))

    out = {}
    for key, x, u in zip(("Mean", "Profile", "Profile+Neighbors"), design(p, aux), design(q, aux_test)):
        reg = HistGradientBoostingRegressor(
            categorical_features=[0],
            early_stopping=False,
            max_iter=70,
            max_leaf_nodes=9,
            min_samples_leaf=75,
            l2_regularization=3,
            random_state=seed,
        )
        reg.fit(x.reshape(-1, x.shape[-1]), abs_error.ravel())
        out[key] = reg.predict(u.reshape(-1, u.shape[-1])).reshape(q.shape)
    return out


def calibrated_scores(view, p, q, error, aux, aux_test, weight=0.25):
    """Rank small errors or combine them with a modeled gain over the median."""
    e = error - error.mean(1, keepdims=True)

    def cost(v):
        return fit(v, e).h @ error

    def gram(t, u):
        return normalize(t @ t.T, u @ t.T)

    full = gram(p, q)
    absfull = combine(full, gram(abs(p), abs(q)))
    h = np.vstack([p, q])
    k = h @ h.T / np.mean((p * p).sum(1))
    # RBF bandwidth chosen by analytical leave-one-out on training errors only.
    options = []
    for gamma in (0.1, 0.5, 1.0):
        A = rbf(k, gamma)
        options.append(fit(normalize(A[: len(p), : len(p)], A[len(p) :, : len(p)]), e))
    blend = tuple(0.9 * g + 0.1 * t for g, t in zip(view, full))
    r = {
        "Global": np.broadcast_to(error.mean(0), q.shape),
        "NeighborSD": aux_test[:, :, 3],
        "LinearProfile": cost(full),
        "AbsoluteProfile": cost(absfull),
        "RBFProfile": min(options, key=lambda f: f.cv_loss).h @ error,
        "Visual": cost(view),
        "Joint": cost(blend),
    }
    r.update(trees(p, q, aux, aux_test, error, 650))
    d = abs(q)
    for key in ("Global", "Mean", "Profile", "Profile+Neighbors", "LinearProfile", "RBFProfile", "Visual", "Joint"):
        # For centered Laplace residuals with mean absolute error s, the following
        # is the expected improvement over the patient's training-median comparator.
        s = r[key].clip(min=0.03)
        benefit = d + s * np.expm1(-d / s)
        r[key + "+Gain"] = s - weight * benefit
        if key in ("LinearProfile", "Joint"):
            for price in (0.1, 0.5, 1.0):
                r[key + f"+Gain{price}"] = s - price * benefit
            r[key + "+Size"] = s - 0.1 * d
    r["Magnitude"] = -d
    return r


def rankers(meta, bank, split, point):
    """Inner held-out predictions and losses in common outer training units.

    point is the outer model's unselected n_query x 50 output (training z scale).
    Never read query outcomes, even when using the historical TCGA table.
    """
    Y, R = training(meta, split.name)
    a, b = split.a, split.b
    t, mu, sd = train_targets(Y[a])
    median = np.median(t, axis=0)
    pred = np.empty_like(t)
    aux = np.empty((*t.shape, 6))
    for c, d in KFold(5, shuffle=True, random_state=650).split(a):
        train, test = a[c], a[d]
        y, m, s = train_targets(Y[train])
        gram = normalize(R[np.ix_(train, train)])
        p = predict(bank.mix(train, test), y, meta["site"][train], gram)
        pred[d] = (p * s + m - mu) / sd
        aux[d] = neighbor_stats(bank, train, test, y, p)
    aux_test = neighbor_stats(bank, a, b, t, point)
    return calibrated_scores(bank.mix(a, b), pred - median, point - median, abs(pred - t), aux, aux_test)


def choose(cost, k):
    order = np.argsort(cost, axis=1, kind="stable")
    return np.argsort(order, axis=1, kind="stable") < k


class PairedAllocation:
    """Orient every matched pair to one of its two pathways at a fixed in-degree."""

    def __init__(self, magnitude, seed=37):
        n, p = magnitude.shape
        if p % 2:
            raise ValueError("An even number of pathways is required")
        self.shape = n, p
        rng = np.random.default_rng(seed)
        order = np.argsort(magnitude, axis=1, kind="stable")
        self.row = np.arange(n).repeat(p // 2)
        self.left = order[:, ::2].ravel()
        self.right = order[:, 1::2].ravel()
        m = len(self.left)
        self.A = coo_matrix(
            (np.repeat([1.0, -1.0], m), (np.r_[self.left, self.right], np.tile(np.arange(m), 2))), shape=(p, m)
        ).tocsr()
        # With even n, all vertex degrees are even and an Euler orientation exists.
        # For odd n, orient one subject's pairs once without labels to set quotas.
        self.quota = np.full(p, n // 2)
        if n % 2:
            reference = rng.integers(n)
            pair = order[reference].reshape(-1, 2)
            self.quota[pair[np.arange(p // 2), rng.integers(0, 2, size=p // 2)]] += 1
        self.b = self.quota - np.bincount(self.right, minlength=p)

    def choose(self, score, balanced=True):
        """Higher scores indicate preferred predictions. No labels are consulted."""
        c = score[self.row, self.right] - score[self.row, self.left]
        if balanced:
            result = linprog(c, A_eq=self.A, b_eq=self.b, bounds=(0, 1), method="highs-ds")
            if not result.success:
                raise RuntimeError(result.message)
            take_left = result.x > 0.5
        else:
            take_left = c <= 0
        mask = np.zeros(self.shape, dtype=bool)
        mask[self.row, np.where(take_left, self.left, self.right)] = True
        if balanced and not np.array_equal(mask.sum(0), self.quota):
            raise ArithmeticError("Split optimum was not integral")
        return mask


def check():
    from itertools import product

    rng = np.random.default_rng(31)
    for n in (3, 4):
        p = 6
        a = rng.normal(size=(n, p))
        z = rng.normal(size=(n, p))
        problem = PairedAllocation(abs(a))
        mask = problem.choose(z)
        assert np.array_equal(mask, problem.choose(z + rng.normal(size=(1, p))))
        best = -np.inf
        for code in product([False, True], repeat=n * p // 2):
            cols = np.where(code, problem.left, problem.right)
            if np.array_equal(np.bincount(cols, minlength=p), problem.quota):
                best = max(best, z[problem.row, cols].sum())
        np.testing.assert_allclose(z[mask].sum(), best, atol=1.0e-8)
    print("Balanced allocation agrees with enumeration and ignores arbitrary pathway offsets.")


if __name__ == "__main__":
    check()
