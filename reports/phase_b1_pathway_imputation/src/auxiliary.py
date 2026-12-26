"""Post-hoc development diagnostics. No original fold 5, additional or external rows.

Evaluate the extent to which rank information beyond the 50 pathway scores
helps. Raw expression is used locally, and only for the 410 development patients.
No patient-level matrices, ID crosswalks or newly selected models are written.
"""

import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.model_selection import KFold, GroupKFold

from model import (
    PENALTIES,
    normalize,
    submatrix,
    combine,
    train_targets,
    fit,
    molecular,
    projection,
    contrast,
    rbf,
    stack,
)

ETA = (0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064)
FIXED = {"Ranks": 0.002, "StackRanks": 0.002, "Matched50": 0.004, "Identity": 0.002, "ImagePrior": 0.002}


def load_aux(args, idx):
    ids = pd.read_csv(args.folds, usecols=["patient_id", "fold"])
    ids = ids.iloc[idx]
    assert (ids.fold < 5).all() and len(ids) == 410
    cases = [v + "-01" for v in ids.patient_id]
    d = pd.read_csv(args.rna, sep="\t", usecols=cases + ["Hugo_Symbol"], low_memory=False)
    names = d.Hugo_Symbol.fillna("").str.strip().str.upper()
    rna = d[cases].dropna().groupby(names).mean().drop(index=["", "NAN"], errors="ignore")
    assert rna.shape == (17496, 410)
    tab = pd.read_csv(args.genes, dtype=str).fillna("")
    hit = set().union(*(set(t.str.strip().str.upper()) for _, t in tab.items()))
    sig = np.flatnonzero(rna.index.isin(hit))
    rest = np.flatnonzero(~rna.index.isin(hit))
    rank = rna.rank(axis=0, method="average").to_numpy().T / len(rna) - 0.5

    def gram(x):
        return x @ x.T / x.shape[1]

    out = {
        "Ranks": gram(rank),
        "Members": gram(rank[:, sig]),
        "Outside": gram(rank[:, rest]),
        "RerankOutside": gram(rna.iloc[rest].rank(axis=0, method="average").to_numpy().T / len(rest) - 0.5),
    }
    for j, seed in enumerate((381, 743, 1225, 2207, 4099)):
        sub = np.random.default_rng(seed).choice(rest, size=len(sig), replace=False)
        out[f"MatchedOutside{j + 1}"] = gram(rank[:, sub])
    with np.load(args.root / "coad/rna_kernel.npz") as z:
        np.testing.assert_allclose(out["Ranks"], z["original"][np.ix_(idx, idx)], atol=1e-9)
    print("sig & outside", len(sig), len(rest), flush=True)
    sets = {k: sorted(set(tab[k].str.strip().str.upper()) - {""}) for k in tab}
    return out, (rank, rna.index, sets)


def rescore(K, Y, a, b, aux, genes):
    """Predict gene ranks before applying the study ssGSEA scoring rule.

    Return only development losses. Identity and two learned readouts show
    how much misscaling of regenerated scores can be removed on training data.
    """
    from cohorts import score

    rank, symbols, sets = genes
    v = combine(*(submatrix(k, a, b) for k in K))
    t, m, s = train_targets(Y[a])
    g = aux["Ranks"][np.ix_(a, a)]
    d, V = np.linalg.eigh(g)
    scores = V * np.sqrt(d.clip(0))
    rank_fit = fit(v, scores)
    base = fit(v, t)
    answer = (Y[b] - m) / s
    cache = {}
    result = {}
    for name, f in (("Rank", rank_fit), ("Path", base)):
        # The rank fitting objective can equivalently use Gram coordinates.
        if f.ridge not in cache:
            z = np.vstack([f.deletion(), f.h]) @ rank[a]
            frame = pd.DataFrame(z.T, index=symbols, columns=["q" + str(i) for i in range(len(z))])
            e = (score(frame, sets) - m) / s
            cache[f.ridge] = e
        x = cache[f.ridge]
        u, q = x[: len(a)], x[len(a) :]
        view = normalize(u @ u.T, q @ u.T)
        resid = t - base.deletion() @ t
        for kind, value in (
            ("Raw", q),
            ("Refit", fit(view, t).h @ t),
            ("Residual", base.h @ t + fit(view, resid).h @ resid),
        ):
            result["ReScore" + name + kind, str(f.ridge)] = ((answer - value) ** 2).mean(1)
    return result


def solve_path(r, lhs, rhs):
    m = r @ lhs
    v = r @ rhs
    for eta in ETA:
        yield eta, solve(m + eta * np.eye(len(r)), v)


def output_kernels(view, y, r):
    """Separable image x output kernels, and principal-axis regularization.

    For an output kernel with eigenvalues w and eigenvectors V, rotated
    responses Y V have independent ridge penalties lambda / w. Both the
    task eigensystem and the image kernel are computed on training rows.
    """
    g, k = view
    d, u = np.linalg.eigh(g)
    d = d.clip(0)
    ku = k @ u
    y = y - y.mean(0)
    for name, matrix in (("Score", y.T @ y), ("Rank", y.T @ r @ y)):
        e, V = np.linalg.eigh(matrix)
        t = y @ V
        z = u.T @ t
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            w = e.clip(0) ** alpha
            w /= w.mean()
            for lam in PENALTIES:
                coeff = w / (d[:, None] * w + lam)
                yield "Task" + name, (alpha, float(lam)), (ku @ (coeff * z)) @ V.T

        # Like per-pathway tuning, use analytic training LOO in a fixed
        # training basis. The outer test is held out of all these steps.
        shrink = d[:, None] / (d[:, None] + PENALTIES)
        den = (1 - 1 / len(g) - u**2 @ shrink).clip(1e-10)
        err = np.stack(
            [np.mean(((t - u @ (s[:, None] * z)) / a[:, None]) ** 2, axis=0) for s, a in zip(shrink.T, den.T)]
        )
        penalty = PENALTIES[err.argmin(0)]
        yield "Axis" + name, "per-axis-LOO", (ku @ (z / (d[:, None] + penalty))) @ V.T


def regress(K, data, a, b, aux, full):
    Y, S = data
    s = S[a]
    n = len(a)
    y, mu, sd = train_targets(Y[a])
    target = (Y[b] - mu) / sd
    v = combine(*(submatrix(k, a, b) for k in K))
    f = fit(v, y)
    point = f.h @ y
    r = normalize(aux["Ranks"][np.ix_(a, a)])
    ops = (f.deletion(), f.deletion(s))
    e = [y - o @ y for o in ops]
    W = np.eye(n) - 0.5 * projection(s)
    C = [contrast(o, s, mode) for o, mode in zip(ops, ("single", "source"))]
    test = contrast(f.h, s)
    lhs = sum(c.T @ W @ c for c in C) / (2 * n)
    rhs = sum(c.T @ W @ u for c, u in zip(C, e)) / (2 * n)
    priors = {"Ranks": r, "Matched50": y @ y.T / 50, "Identity": normalize(np.eye(n)), "ImagePrior": v[0]}
    k = priors["Matched50"]
    for gamma in (0.1, 1.0, 4.0):
        priors[f"RBF50_{gamma:g}"] = normalize(rbf(k, gamma))
    priors["Poly50"] = normalize((1 + k) ** 2)
    unweighted = sum(o.T @ o for o in ops) / (2 * n)
    residual = sum(o.T @ u for o, u in zip(ops, e)) / (2 * n)
    out = {}

    def add(group, name, pred):
        out[group, str(name)] = np.mean((target - pred) ** 2, axis=1)

    add("Direct", "raw", point)
    for task, setting, prediction in output_kernels(v, y, r):
        add(task, setting, prediction)
    for name, kernel in priors.items():
        family = name if name in FIXED else "Nonlinear50"
        for eta, delta in solve_path(kernel, lhs, rhs):
            h = point + test @ delta
            add(family, (name, eta), h)
            if full and eta == FIXED.get(name):
                add(name + "Fixed", "raw", h)
                if name == "Ranks":
                    np.testing.assert_allclose(h, molecular(f, y, s, r), atol=1e-8)
    for eta, delta in solve_path(r, unweighted, residual):
        h = point + f.h @ delta
        add("StackRanks", eta, h)
        if full and eta == FIXED["StackRanks"]:
            add("StackRanksFixed", "raw", h)
            np.testing.assert_allclose(h, f.h @ stack(y, r, ops), atol=1e-8)
    # Conventional residual regression on the 50 predicted scores after both deletions.
    x = np.vstack([o @ y for o in ops])
    err = np.vstack(e)
    g = np.vstack([x, point])
    k = g @ g.T / np.sum(x * x, axis=1).mean()
    for gamma in (0.0, 0.1, 1.0, 4.0):
        value = rbf(k, gamma) if gamma else k
        u, t = normalize(value[: len(x), : len(x)], value[len(x) :, : len(x)])
        d, V = np.linalg.eigh(u)
        scale = V.T @ (err - err.mean(0))
        cross = t @ V
        for eta in ETA:
            z = point + err.mean(0) + cross @ (scale / (d.clip(0)[:, None] + len(x) * eta))
            add("Residual50", (gamma, eta), z)
    # Squared-loss student exposed to convex combinations of the labels and
    # a kernel teacher's training response. The image smoother stays fixed.
    for beta in (0.01, 0.1, 1.0, 10.0, 100.0):
        teacher = r @ solve(r + beta * np.eye(n), y, assume_a="pos")
        for alpha in (0.25, 0.5, 1.0):
            add("Distill", (beta, alpha), f.h @ ((1 - alpha) * y + alpha * teacher))
    if full:
        for name, R in aux.items():
            if name == "Ranks":
                continue
            rk = normalize(R[np.ix_(a, a)])
            h = molecular(f, y, s, rk)
            add(name, "raw", h)
    return out


def cv(a, sites, group):
    return GroupKFold(4).split(a, groups=sites[a]) if group else KFold(4, shuffle=True, random_state=650).split(a)


def run(args):
    with np.load(args.root / "meta.npz") as z:
        keep = np.flatnonzero(z["fold"] != 5)
        Y, S, hist = [z[k][keep] for k in ("y", "site", "fold")]
    aux, genes = load_aux(args, keep)
    with np.load(args.root / "meta.npz") as h:
        assert list(genes[2]) == list(h["names"])
    table = []
    for enc in ("uni", "conch"):
        with np.load(args.root / (enc + "_kernels.npz")) as z:
            K = [z[k][np.ix_(keep, keep)] for k in ("bag", "adj")]
        for g in (False, True):
            scheme = "source" if g else "patient"
            parts = (
                cv(np.arange(len(Y)), S, True)
                if g
                else [(np.flatnonzero(hist != j), np.flatnonzero(hist == j)) for j in range(1, 5)]
            )
            for fold, (a, b) in enumerate(parts, 1):
                val = defaultdict(float)
                for i, j in cv(a, S, g):
                    for key, err in regress(K, (Y, S), a[i], a[j], aux, False).items():
                        val[key] += err.sum() / len(a)
                test = regress(K, (Y, S), a, b, aux, True)
                test.update(rescore(K, Y, a, b, aux, genes))
                for name in sorted({k for k, j in test}):
                    keys = [q for q in test if q[0] == name]
                    best = min(keys, key=val.get) if len(keys) > 1 else keys[0]
                    e = test[best]
                    diff = e - test["RanksFixed", "raw"]
                    table.append(
                        dict(
                            encoder=enc,
                            split=scheme,
                            fold=fold,
                            n=len(b),
                            method=name,
                            tuning_options=len(keys),
                            chosen=best[1],
                            mse=e.mean(),
                            gain_of_fixed_ranks=diff.mean(),
                        )
                    )
                print(enc, scheme, fold, flush=True)
    table = pd.DataFrame(table)
    table.to_csv(args.out, index=False, float_format="%.10g")
    table["error"] = table.n * table.mse
    print((table.groupby(["encoder", "split", "method"]).error.sum() / len(Y)).unstack([0, 1]).round(5).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folds", "genes", "rna"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--root", type=Path, default=Path("private"))
    p.add_argument("--out", type=Path, default=Path("results/auxiliary.csv"))
    run(p.parse_args())
