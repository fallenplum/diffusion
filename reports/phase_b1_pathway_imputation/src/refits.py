"""Split sensitivity of locked regressions. Historical folds 1-4 only.

Repeated out-of-fold scores share subjects. They measure sensitivity to splits
and refitting, and must not be treated as independent samples for inference.
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from model import fit, molecular, train_targets, normalize, stack, submatrix, combine


def partition(seed, s, grouped):
    rng = np.random.default_rng(seed)
    n = len(s)
    fold = np.zeros(n, int)
    if not grouped:
        fold[rng.permutation(n)] = np.arange(n) % 4
    else:
        levels, counts = np.unique(s, return_counts=True)
        largest = levels[counts.argmax()]
        size = np.zeros(4, int)
        for site in np.r_[largest, rng.permutation(levels[levels != largest])]:
            f = int(size.argmin())
            fold[s == site] = f
            size[f] += np.sum(s == site)
    for j in range(4):
        a, b = np.flatnonzero(fold != j), np.flatnonzero(fold == j)
        if grouped:
            assert not np.isin(s[b], s[a]).any()
        yield a, b


def predictions(k, y, r, s, a, b):
    t, m, d = train_targets(y[a])
    v = combine(*(submatrix(g, a, b) for g in k))
    f = fit(v, t)
    aa = normalize(r[np.ix_(a, a)])
    site = s[a]
    perm = (f.deletion(), f.deletion(site))
    label = t @ t.T / t.shape[1]
    pred = {
        "Direct": f.h @ t,
        "Matched50": molecular(f, t, site, label, eta=0.004),
        "Matched50Equal": molecular(f, t, site, label),
        "StackRanks": f.h @ stack(t, aa, perm),
        "Contrast": molecular(f, t, site, aa),
    }
    obs = (y[b] - m) / d
    return pd.DataFrame({k: np.mean((u - obs) ** 2, axis=1) for k, u in pred.items()}, index=b)


def run(root, dest):
    with np.load(root / "meta.npz") as h:
        ids = np.flatnonzero(h["fold"] < 5)
        s = h["site"][ids]
        y = {"original": h["y"][ids]}
        assert len(y["original"]) == 410
    with np.load(root / "coad/targets.npz") as h:
        y["shared"] = h["source"][ids]
    with np.load(root / "coad/rna_kernel.npz") as z:
        r = {p: z[p][np.ix_(ids, ids)] for p in y}
    rows = []
    for enc in ("uni", "conch"):
        with np.load(root / (enc + "_kernels.npz")) as z:
            k = [z[key][np.ix_(ids, ids)] for key in ("bag", "adj")]
        for panel in y if enc == "uni" else ("original",):
            for grouped in (False, True):
                for seed in range(101, 131):
                    cv = list(partition(seed, s, grouped))
                    q = pd.concat([predictions(k, y[panel], r[panel], s, a, b) for a, b in cv])
                    assert len(q) == len(s) and q.index.is_unique
                    score = q.mean()
                    gain = (score - score["Contrast"]).drop("Contrast")
                    sizes = [len(b) for _, b in cv]
                    rows.append(
                        dict(
                            encoder=enc,
                            panel=panel,
                            split="source" if grouped else "patient",
                            seed=seed,
                            smallest_fold=min(sizes),
                            largest_fold=max(sizes),
                            **score.to_dict(),
                            **{"gain_over_" + k: v for k, v in gain.items()},
                        )
                    )
                print(enc, panel, grouped, "finished", flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(dest, index=False, float_format="%.10g")
    print(
        results.groupby(["encoder", "panel", "split"])[
            ["gain_over_" + s for s in ("Direct", "Matched50", "StackRanks")]
        ]
        .agg(["mean", "min", "max"])
        .round(5)
        .to_string()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("private"))
    p.add_argument("--out", type=Path, default=Path("results/refits.csv"))
    a = p.parse_args()
    run(a.root, a.out)
