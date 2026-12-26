"""Post-hoc development-only study. No fold 5, extra or external test rows."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, GroupKFold
from model import normalize, fit, molecular, train_targets, submatrix, combine


def evaluate(K, Y, R, S, a, b):
    v = combine(*(submatrix(g, a, b) for g in K))
    y, mu, sd = train_targets(Y[a])
    f = fit(v, y)
    d = f.h @ y
    z = molecular(f, y, S[a], normalize(R[np.ix_(a, a)]))
    return d, z - d, mu, sd


def calibration(K, Y, R, S, a):
    product = energy = 0.0
    for cv in (KFold(5, shuffle=True, random_state=650), GroupKFold(5)):
        for i, j in cv.split(a, groups=S[a] if isinstance(cv, GroupKFold) else None):
            d, delta, m, sd = evaluate(K, Y, R, S, a[i], a[j])
            product += np.sum(((Y[a[j]] - m) / sd - d) * delta)
            energy += np.sum(delta**2)
    return np.clip(product / energy, 0.0, 1.0)


def main():
    root = Path("private")
    with np.load(root / "meta.npz") as z:
        ok = np.flatnonzero(z["fold"] != 5)
        Y = z["y"][ok]
        S = z["site"][ok]
        hist = z["fold"][ok]
    with np.load(root / "coad/rna_kernel.npz") as z:
        R = z["original"][np.ix_(ok, ok)]
    group = np.zeros(len(S), int)
    for k, (_, b) in enumerate(GroupKFold(4).split(Y, groups=S)):
        group[b] = k + 1
    rows = []
    for encoder in ["uni", "conch"]:
        with np.load(root / (encoder + "_kernels.npz")) as z:
            K = [z[k][np.ix_(ok, ok)] for k in ("bag", "adj")]
        for scheme, f in [("patient", hist), ("source", group)]:
            for pct in [25, 50, 100]:
                for seed in [37, 73, 109] if pct < 100 else [37]:
                    item = []
                    for fold in range(1, 5):
                        pool = np.flatnonzero(f != fold)
                        a = (
                            np.random.default_rng(seed + fold).permutation(pool)[: len(pool) * pct // 100]
                            if pct < 100
                            else pool
                        )
                        b = np.flatnonzero(f == fold)
                        w = calibration(K, Y, R, S, a)
                        p, dx, m, sd = evaluate(K, Y, R, S, a, b)
                        scale = Y[pool].std(0)
                        e = (Y[b] - m - p * sd) / scale
                        change = dx * sd / scale
                        item.append(
                            np.stack(
                                [
                                    np.full(len(b), w),
                                    (e * e).mean(1),
                                    ((e - change) ** 2).mean(1),
                                    ((e - w * change) ** 2).mean(1),
                                    (2 * e * change).mean(1),
                                    (change**2).mean(1),
                                ],
                                axis=1,
                            )
                        )
                    x = np.concatenate(item).mean(0)
                    rows.append([encoder, scheme, pct, seed, *x])
                print(encoder, scheme, pct, flush=True)
    df = pd.DataFrame(
        rows, columns=["encoder", "scheme", "pct", "seed", "w", "direct", "main", "cvweighted", "alignment", "energy"]
    )
    df.to_csv(root / "limited.csv", index=False)
    print(
        df.groupby(["encoder", "scheme", "pct"])[["w", "direct", "main", "cvweighted", "alignment", "energy"]]
        .mean()
        .round(5)
        .to_string()
    )


if __name__ == "__main__":
    main()
