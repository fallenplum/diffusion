"""Fit image regressions, training-only molecular controls and risk rankings.

The --develop smoke run uses only historical folds 1-4. The full run makes
predictions without accessing held-out outcomes. See report.py for evaluation.
"""

from pathlib import Path
from collections import defaultdict
from time import perf_counter
import argparse

import numpy as np
from scipy.linalg import solve

from model import PENALTIES, normalize, fit, molecular, stack, train_targets
from splits import inputs, Library, splits, split_targets, NUM, score
from risk import rankers
from baselines import bridge


def targetwise(view, y):
    """Analytic leave-one-out penalty selection separately for every pathway."""
    g, k = view
    d, u = np.linalg.eigh(g)
    d = d.clip(min=0)
    sh = d[:, None] / (d[:, None] + PENALTIES)
    den = (1 - 1 / len(g) - (u * u) @ sh).clip(min=1e-10)
    z = u.T @ y
    loss = np.stack([np.mean(((y - u @ (s[:, None] * z)) / h[:, None]) ** 2, axis=0) for s, h in zip(sh.T, den.T)])
    ridge = PENALTIES[loss.argmin(0)]
    return k @ u @ (z / (d[:, None] + ridge))


def squared_dist(bank, keys, a, b):
    train = 0.0
    query = 0.0
    for key in keys:
        g, c, d = bank.raw(key, a, b)
        scale = max(np.diag(g).mean() - g.mean(), 1e-12)
        train += (np.diag(g) + np.diag(g)[:, None] - 2 * g).clip(0) / scale
        query += (np.diag(g) + d[:, None] - 2 * c).clip(0) / scale
    return train / len(keys), query / len(keys)


def candidates(bank, keys, a, b, y, radial=True):
    yield "linear", fit(bank.mix(a, b, keys), y)
    if radial:
        train, query = squared_dist(bank, keys, a, b)
        for gamma in (0.05, 0.25, 0.5, 1.0, 2.0):
            v = normalize(np.exp(-gamma * train), np.exp(-gamma * query))
            yield f"rbf{gamma}", fit(v, y)


def baselines(meta, bank, split, y, info):
    a, b = split.a, split.b
    pred = {"Intercept": np.zeros((len(b), y.shape[1]))}
    if split.name in ("history", "site"):
        X = meta["titan"].astype(float)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        xx, tx = X[a] @ X[a].T, X[b] @ X[a].T
        pred["TITAN"] = fit(normalize(xx, tx), y).h @ y
        # Fixed reference retained from the initial feasibility study.
        m = X[a].mean(0)
        train = X[a] - m
        pred["TITANfixed"] = (X[b] - m) @ train.T @ solve(train @ train.T + np.eye(len(a)), y, assume_a="pos")
    configs = {
        "Mean": ("mean",),
        "MeanSD": ("mean", "sd"),
        "GlobalCov": ("bag",),
        "Appearance": ("bag", "morph"),
        "Physical": ("bag", "lap"),
        "Context": ("adj",),
        "Direct": ("bag", "adj"),
        "Grid": ("grid",),
    }
    best = None
    chosen = None
    for name, keys in configs.items():
        for kind, f in candidates(bank, keys, a, b, y, radial=name != "Grid"):
            if kind == "linear":
                pred[name] = f.h @ y
                if name == "Direct":
                    info["lambda"] = f.ridge
            if name != "Grid" and (best is None or f.cv_loss < best.cv_loss):
                best = f
                chosen = name + "/" + kind
    pred["DirectSearch"] = best.h @ y
    info["search"] = chosen
    info["search_lambda"] = best.ridge
    pred["DirectPerTask"] = targetwise(bank.mix(a, b), y)
    if "bag512" in bank.keys(split.name):
        for key, cols in [("MeanSD512", ("mean512", "sd512")), ("Cov512", ("bag512",))]:
            pred[key] = fit(bank.mix(a, b, cols), y).h @ y
    if "mmd5" in bank.keys(split.name):
        best = None
        for scale in ("mmd5", "mmd10", "mmd20"):
            for kind, f in candidates(bank, (scale,), a, b, y):
                if best is None or f.cv_loss < best.cv_loss:
                    best = f
                    info["mmd"] = scale + "/" + kind
        pred["HistoKernel"] = best.h @ y
    return pred


def rotations(r, y, s, number=10):
    """Rotate rank residuals, retaining alignment with all outcomes and site means.

    An algebraic diagnostic. The surrogate rows are not required to be ranks.
    No exchangeability or randomization-test claim is made.
    """
    design = np.column_stack((y, s[:, None] == np.unique(s)))
    u, d, _ = np.linalg.svd(design, full_matrices=True)
    cut = int((d > d.max() * 1e-10).sum())
    base = u[:, :cut]
    residual = u[:, cut:]
    h = base @ base.T
    A = h @ r @ h
    q = np.eye(len(h)) - h
    B = q @ r @ q
    yield "RankSpan", normalize(A)
    yield "RankBlock", A + B
    yield "RankIsotropic", A + q * (np.trace(B) / residual.shape[1])
    rng = np.random.default_rng(6102)
    for j in range(number):
        q, t = np.linalg.qr(rng.standard_normal((residual.shape[1],) * 2))
        op = h + residual @ (q * np.sign(np.diag(t))) @ residual.T
        yield "Rotate" + str(j + 1), op @ r @ op.T


def corrections(meta, bank, split, y, r, info):
    a, b = split.a, split.b
    s = meta["site"][a]
    v = bank.mix(a, b)
    f = fit(v, y)
    single, group = f.deletion(), f.deletion(s)
    task = y @ y.T / y.shape[1]
    pred = {
        "Contrast": molecular(f, y, s, r),
        "HalfPenalty": molecular(f, y, s, r, eta=0.001),
        "DoublePenalty": molecular(f, y, s, r, eta=0.004),
        "OnlyPatient": molecular(f, y, s, r, mode="single"),
        "OnlySite": molecular(f, y, s, r, mode="source"),
        "NoWithinLoss": molecular(f, y, s, r, within=0.0),
        "NoSiteContrast": molecular(f, y, s, r, frac=0.0),
        "NoAnchor": molecular(f, y, s, r, anchor=False, eta=0.001),
        "Matched50": molecular(f, y, s, task, eta=0.004),
        "Matched50Equal": molecular(f, y, s, task),
        "Stack50": f.h @ stack(y, task, (single, group), penalty=0.004),
        "Stack50LOO": f.h @ stack(y, task, (single,), penalty=0.002),
        "StackRanks": f.h @ stack(y, r, (single, group)),
        "StackRanksLOO": f.h @ stack(y, r, (single,)),
        "StackRanksFree": f.h @ stack(y, r, (single, group), penalty=0.001, anchor=False),
    }
    # In-sample regression on the rank features, or simple kernel label smoothing.
    same = np.eye(len(y)) - f.ridge * f.q
    pred["InSample"] = f.h @ stack(y, r, (same,))
    smoothed = r @ solve(r + 0.5 * np.eye(len(y)), y, assume_a="pos")
    pred["SmoothRanks"] = fit(v, smoothed).h @ smoothed
    pred.update({"Bridge_" + k: p for k, p in bridge(v, y, r).items()})
    # Replace only one view of the image kernel at a time.
    views = {
        "BagContrast": ("bag",),
        "AppearanceContrast": ("bag", "morph"),
        "PhysicalContrast": ("bag", "lap"),
        "MeanSDContrast": ("mean", "sd"),
        "ContextContrast": ("adj",),
    }
    if "bag512" in bank.keys(split.name):
        views["Cov512Contrast"] = ("bag512",)
    for name, keys in views.items():
        m = fit(bank.mix(a, b, keys), y)
        pred[name] = molecular(m, y, s, r)
    for i in range(1, 6):
        key = f"perm{i}"
        if key not in bank.keys(split.name):
            continue
        m = fit(bank.mix(a, b, ("bag", key)), y)
        pred[f"Shuffle{i}"] = molecular(m, y, s, r)
        pred[f"ShuffleDirect{i}"] = m.h @ y
    rng = np.random.default_rng(2026)
    for j in range(5):
        perm = rng.permutation(len(s))
        same_site = np.arange(len(s))
        for site in np.unique(s):
            rows = np.flatnonzero(s == site)
            same_site[rows] = rng.permutation(rows)
        pred["RankShuffle" + str(j + 1)] = molecular(f, y, s, r[np.ix_(perm, perm)])
        pred["RankWithin" + str(j + 1)] = molecular(f, y, s, r[np.ix_(same_site, same_site)])
        pred["SiteShuffle" + str(j + 1)] = molecular(f, y, rng.permutation(s), r)
    for name, aux in rotations(r, y, s):
        pred[name] = molecular(f, y, s, aux)
    return pred


def reduced_training(meta, bank, split, mu, sd):
    """Nested prefixes. The full-training scale is used only as the evaluation unit."""
    for seed in (37, 73, 109):
        order = np.random.default_rng(seed + split.number).permutation(split.a)
        for pct in (25, 50):
            a = order[: len(order) * pct // 100]
            site = meta["site"][a]
            y, m, s = train_targets(meta["y"][a])
            v = bank.mix(a, split.b)
            r = normalize(meta["rna"][np.ix_(a, a)])
            f = fit(v, y)
            ops = f.deletion(), f.deletion(site)
            for name, p in [
                ("Direct", f.h @ y),
                ("Stack50", f.h @ stack(y, y @ y.T / 50, ops, 0.004)),
                ("StackRanks", f.h @ stack(y, r, ops)),
                ("Contrast", molecular(f, y, site, r)),
            ]:
                yield f"{name}_{pct}_{seed}", (p * s + m - mu) / sd


def main(args):
    root = args.root
    started = perf_counter()
    full = args.encoder == "uni"
    schemes = ["history", "site"] + (["extra", "external"] if full else [])
    if args.develop:
        schemes = ["development"]
    external = "external" in schemes
    meta = inputs(root, external)
    bank = Library(root, args.encoder, external, include_mmd=full)
    data = {}
    params = []
    elapsed = defaultdict(float)
    for split in splits(meta, schemes):
        y, mu, sd, r = split_targets(meta, split)
        info = {}
        t = perf_counter()
        v = bank.mix(split.a, split.b)
        f = fit(v, y)
        central = molecular(f, y, meta["site"][split.a], r)
        t1 = perf_counter()
        pred = baselines(meta, bank, split, y, info)
        pred.update(corrections(meta, bank, split, y, r, info))
        np.testing.assert_allclose(pred["Contrast"], central, atol=1.0e-8)
        t2 = perf_counter()
        costs = rankers(meta, bank, split, central)
        t3 = perf_counter()
        curves = dict(reduced_training(meta, bank, split, mu, sd)) if full and split.name in ("history", "site") else {}
        t4 = perf_counter()
        for key, sec in [("model", t1 - t), ("controls", t2 - t1), ("risk", t3 - t2), ("curves", t4 - t3)]:
            info[key + "_s"] = sec
            elapsed[key] += sec
        params.append(dict(scheme=split.name, fold=split.number, **info))
        for kind, items in [("pred", pred), ("cost", costs), ("curves", curves)]:
            for name, p in items.items():
                key = "__".join((kind, split.name, name))
                if key not in data:
                    data[key] = np.full((NUM[split.name], 50), np.nan, dtype=float)
                data[key][split.rows] = p
        print(args.encoder, split.name, split.number, "elapsed_s", round(perf_counter() - started, 2), flush=True)
        if args.develop:
            truth = (meta["y"][split.b] - mu) / sd
            print({k: score(truth, pred[k]).round(5) for k in ("Direct", "DirectSearch", "Contrast", "Bridge_ridge")})
            assert all(np.isfinite(p).all() for p in list(pred.values()) + list(costs.values()))
            return
    if not all(np.isfinite(t).all() for t in data.values()):
        raise ValueError("Incomplete predictions")
    for key in params[0]:
        data["config__" + key] = np.array([row.get(key, "unavailable") if key == "mmd" else row[key] for row in params])
    np.savez(root / (args.encoder + "_predictions.npz"), **data)
    print("total_s", round(perf_counter() - started, 2), dict(elapsed), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("private"))
    p.add_argument("--encoder", choices=["uni", "conch"], default="uni")
    p.add_argument("--develop", action="store_true")
    main(p.parse_args())
