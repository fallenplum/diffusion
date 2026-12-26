"""Post-hoc, additive attribution of the locked image-only correction.

Read saved predictions and penalties. No hyperparameter selection, alternate
deployment model or adjustment using held-out outcomes. Decompose the same
patient-wise improvement in donor coordinates and in the query batch.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import orth

from model import fit, molecular
from report import cases, boot, interval
from splits import inputs, Library, splits, split_targets, NUM


def parts(x, y, s):
    """Nested projection. The labels are assigned the shared subspace first."""
    base = np.column_stack((np.ones(len(y)), y))
    q = orth(base, rcond=1e-10)
    qs = orth(np.column_stack((base, s)), rcond=1e-10)
    a = q @ (q.T @ x)
    b = qs @ (qs.T @ x)
    return (a, b - a, x - b), (q.shape[1], qs.shape[1])


def split_effects(meta, lib, z, sp, point, pred):
    a, b = sp.a, sp.b
    y, mu, sd, r = split_targets(meta, sp)
    s = meta["site"][a]
    F = (s[:, None] == np.unique(s)).astype(float)
    where = (z["config__scheme"] == sp.name) & (z["config__fold"] == sp.number)
    penalty = z["config__lambda"][where]
    assert len(penalty) == 1
    f = fit(lib.mix(a, b), y, penalties=penalty)
    T = molecular(replace(f, h=np.eye(len(y))), y, s, r) - y
    np.testing.assert_allclose(f.h @ y, point, atol=1e-8)
    delta = pred - point
    np.testing.assert_allclose(f.h @ T, delta, atol=1e-8)
    for domain, x, labels, source in (("donors", T, y, F), ("queries", delta, point, f.h @ F)):
        chunks, (rank, expanded) = parts(x, labels, source)
        if rank == len(x):
            continue
        # If the second design spans all queries, a residual there has no interpretation.
        if expanded == len(x):
            chunks = (chunks[0], chunks[1] + chunks[2])
            names = ("linear50", "beyond50")
        else:
            names = ("linear50", "source_extra", "beyond50_and_source")
        shares = np.array([np.sum(v**2) for v in chunks]) / np.sum(x**2)
        components = [f.h @ v for v in chunks] if domain == "donors" else chunks
        np.testing.assert_allclose(sum(components), delta, atol=1e-8)
        np.testing.assert_allclose(sum(shares), 1.0, atol=1e-7)
        for name, c, share in zip(names, components, shares):
            yield domain, name, c, [len(x), rank, expanded, len(x) - expanded, share]


def analyze(root, meta, enc, lib, z, scheme):
    name = "history" if scheme == "fold5" else scheme
    selected = meta["fold"] == 5 if scheme == "fold5" else np.ones(NUM[name], bool)
    p = z["pred__" + name + "__Direct"]
    u = z["pred__" + name + "__Contrast"]
    values = {}
    for sp in splits(meta, [name]):
        if scheme == "fold5" and sp.number != 5:
            continue
        q = sp.rows
        for dom, part, c, desc in split_effects(meta, lib, z, sp, p[q], u[q]):
            key = (dom, part)
            if key not in values:
                values[key] = np.full(p.shape, np.nan), np.full((len(p), len(desc)), np.nan)
            values[key][0][q] = c
            values[key][1][q] = desc
    # Only from this point are the true responses of held-out patients used.
    obs = cases(root, meta, name).subset(selected)
    p = p[selected]
    u = u[selected]
    gain = ((obs.y - p) ** 2 - (obs.y - u) ** 2).mean(1)
    delta = u - p
    patient = boot(len(p))
    cluster = boot(len(p), obs.site) if scheme == "site" else None
    total = {}
    for (dom, part), (c, d) in values.items():
        c = c[selected]
        d = d[selected]
        if not np.isfinite(c).all():
            raise ValueError("Incompatible ranks across splits")
        # Average marginal gain over all possible orders of the components.
        g = (c * ((obs.y - p) + (obs.y - u))).mean(1)
        total[dom] = total.get(dom, 0) + g
        lo, hi = interval(patient @ g)
        sl, sh = (np.nan, np.nan) if cluster is None else interval(cluster @ g)
        yield dict(
            encoder=enc,
            split=scheme,
            n=len(p),
            space=dom,
            part=part,
            contribution=g.mean(),
            patient_lo=lo,
            patient_hi=hi,
            site_lo=sl,
            site_hi=sh,
            total_gain=gain.mean(),
            twice_inner=np.mean(2 * c * (obs.y - p)),
            energy=np.mean(c * c),
            interaction=np.mean(c * (delta - c)),
            projected_energy_fraction=d[:, 4].mean(),
            min_rows=int(d[:, 0].min()),
            max_rows=int(d[:, 0].max()),
            rank50_min=int(d[:, 1].min()),
            rank50_max=int(d[:, 1].max()),
            rank_joint_min=int(d[:, 2].min()),
            rank_joint_max=int(d[:, 2].max()),
            residual_df_min=int(d[:, 3].min()),
            residual_df_max=int(d[:, 3].max()),
        )
    for sum_parts in total.values():
        np.testing.assert_allclose(sum_parts, gain, atol=1e-8)


def run(root, out):
    meta = inputs(root, external=True)
    rows = []
    for enc in ("uni", "conch"):
        lib = Library(root, enc, external=enc == "uni", only=("bag", "adj"))
        with np.load(root / (enc + "_predictions.npz")) as z:
            for scheme in ["history", "fold5", "site"] + (["extra", "external"] if enc == "uni" else []):
                rows.extend(analyze(root, meta, enc, lib, z, scheme))
    result = pd.DataFrame(rows)
    result.to_csv(out, index=False, float_format="%.10g")
    print(result.pivot(index=["encoder", "split", "space"], columns="part", values="contribution").round(6).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("private"))
    p.add_argument("--out", type=Path, default=Path("results/attribution.csv"))
    args = p.parse_args()
    run(args.root, args.out)
