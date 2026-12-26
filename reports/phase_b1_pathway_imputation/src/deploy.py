"""Compile the frozen 512-case model into a patient-independent affine readout.

The compiled arrays are private learned parameters. Never distribute them.
Single-patient inference reads only the parameters and the supplied UNI2-h
section features. No RNA, site, other patients or shared reference bank is used.
"""

from dataclasses import replace
from pathlib import Path
from time import perf_counter
import argparse

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold

from model import fit, molecular, normalize, predict, train_targets
from splits import inputs, Library
from vision import Slides, embed, edges, fields, pack_matrix, upper_triangle

CHANNELS = ("bag", "adj")
DIM = 1536


def operators(root):
    """Analytically absorb both the molecular correction and the profile term."""
    meta = inputs(root)
    lib = Library(root, "uni", only=CHANNELS)
    Y = meta["y"]
    R = meta["rna"]
    s = meta["site"]
    y, mu, sd = train_targets(Y)
    med = np.median(y, axis=0)
    rows = np.arange(len(y))
    v = lib.mix(rows, rows)
    f = fit(v, y)
    # Identity readout exposes the corrected training responses before query weighting.
    T = molecular(replace(f, h=np.eye(len(y))), y, s, normalize(R))
    beta = f.q @ T
    P = np.empty_like(y)
    for a, b in KFold(5, shuffle=True, random_state=650).split(rows):
        t, m, h = train_targets(Y[a])
        p = predict(lib.mix(a, b), t, s[a], normalize(R[np.ix_(a, a)]))
        P[b] = (p * h + m - mu) / sd
    err = abs(P - y)
    P -= med
    A = P @ P.T
    aux = normalize(A, A)
    joint = tuple(0.9 * x + 0.1 * u for x, u in zip(v, aux))
    g = fit(joint, err - err.mean(1, keepdims=True))
    gamma = g.q @ err
    B = 0.1 * (P - P.mean(0)).T @ gamma / (np.diag(A).mean() - A.mean())
    # Query-independent part and weights in the normalized image kernel.
    intercept = np.r_[T.mean(0), err.mean(0) + (T.mean(0) - med - P.mean(0)) @ B]
    coeff = np.column_stack([beta, 0.9 * gamma + beta @ B])
    coeff -= coeff.mean(0)
    params = dict(mu=mu, sd=sd, median=med, names=meta["names"])
    return lib, coeff, intercept, params


def priced(raw, median):
    point = raw[:, :50]
    risk = raw[:, 50:].clip(min=0.03)
    d = abs(point - median)
    return risk - 0.25 * (d + risk * np.expm1(-d / risk))


def check_predictions(root, raw, med, rtol=1.0e-7):
    """Numerical equivalence on cached predictions, without any query outcomes."""
    price = priced(raw, med)
    with np.load(root / "uni_predictions.npz") as z:
        expected = np.column_stack([z["pred__extra__Contrast"], z["cost__extra__Joint"]])
        delta = abs(expected - raw)
        e = z["cost__extra__Joint+Gain"]
        correct = np.argsort(e, axis=1)[:, :25]
    chosen = np.argsort(price, axis=1)[:, :25]
    matches = (np.sort(correct, axis=1) == np.sort(chosen, axis=1)).all(1)
    print(
        "queries",
        len(raw),
        "max errors",
        delta[:, :50].max(),
        delta[:, 50:].max(),
        "same priced half-lists",
        int(matches.sum()),
        flush=True,
    )
    np.testing.assert_allclose(expected, raw, atol=rtol, rtol=rtol)


def check_kernel(root):
    lib, coef, z, params = operators(root)
    query = lib.mix(np.arange(512), np.arange(512, 557))[1]
    check_predictions(root, z + query @ coef, params["median"])


def embed_input(filename, device, upper):
    with h5py.File(filename, "r") as h:
        x = h["features"][()]
        if x.shape[-1] != DIM:
            raise ValueError("Expected 1536-dimensional UNI2-h features")
        feats = x.reshape(-1, DIM).astype("f2")
        xy = h["coords"][()].reshape(-1, 2)
        attr = h["coords"].attrs
        step = attr.get("patch_size_level0")
        if step is None and attr.get("patch_level", None) == 0:
            step = attr.get("step_size")
        if step is None or int(step) != 512:
            raise ValueError("Provide the original 512 level-zero pixel grid at the study scale.")
        if len(xy) != len(feats) or not np.isfinite(feats).all() or len(xy) < 9:
            raise ValueError("Missing, misaligned, or too few tiles")
    x = torch.as_tensor(feats, device=device, dtype=torch.float32)
    a, b = edges(xy, int(step))
    if len(a) == 0:
        raise ValueError("No connected 4-neighbour tiles")
    i, j = [torch.as_tensor(v, device=device) for v in (a, b)]
    deg = np.bincount(np.r_[a, b], minlength=len(x))
    return {name: pack_matrix(u, "sqrt", upper).cpu() for name, u in fields(x - x.mean(0), i, j, deg, 0, CHANNELS)}


@torch.no_grad()
def compile_readout(root, model, device):
    start = perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    lib, coef, base, params = operators(root)
    upper = upper_triangle(DIM, device)
    with h5py.File(root / "uni.h5") as handle:
        case = Slides(handle)
        data = embed(case, np.arange(case.n), "sqrt", CHANNELS, device, upper, start)
    coeff = torch.as_tensor(coef, device=device, dtype=torch.float64)
    intercept = torch.as_tensor(base.copy(), device=device)
    for name in CHANNELS:
        features = data.pop(name)
        k = lib.banks[name][: len(coef), : len(coef)]
        scale = (k.diagonal().mean() - k.mean()) * len(CHANNELS)
        blocks = []
        for x in features.split(16384, dim=1):
            u = x.to(device=device, dtype=torch.float64)
            w = (u.T @ coeff / scale).float()
            intercept -= u.mean(0) @ w.double()
            blocks.append(w.cpu().numpy())
        params[name] = np.concatenate(blocks, axis=0)
        del features, blocks, x, u
    params["intercept"] = intercept.cpu().numpy()
    np.savez(model, **params)
    print("compile seconds", round(perf_counter() - start, 2), "bytes", model.stat().st_size, flush=True)


def apply(data, model, device):
    pred = torch.as_tensor(model["intercept"], device=device).expand(len(data["bag"]), -1).clone()
    for key in CHANNELS:
        w = torch.as_tensor(model[key])
        for j in range(0, len(w), 16384):
            part = slice(j, j + 16384)
            pred += data[key][:, part].to(device, dtype=torch.float64) @ w[part].to(device, dtype=torch.float64)
    return pred.cpu().numpy()


@torch.no_grad()
def verify(root, model, device):
    t = perf_counter()
    upper = upper_triangle(DIM, device)
    with h5py.File(root / "extension/uni.h5") as h:
        query = Slides(h)
        x = embed(query, np.arange(query.n), "sqrt", CHANNELS, device, upper, t)
    with np.load(model) as m:
        raw = apply(x, m, device)
        print("batch inference seconds", round(perf_counter() - t, 2), flush=True)
        check_predictions(root, raw, m["median"], rtol=2.0e-4)


@torch.no_grad()
def infer(model, files, out, device):
    """All --slides files must be from the same individual and the same encoder."""
    t = perf_counter()
    upper = upper_triangle(DIM, device)
    values = [embed_input(file, device, upper) for file in files]
    x = {k: torch.stack([v[k] for v in values]).mean(0, keepdims=True) for k in CHANNELS}
    with np.load(model) as m:
        raw = apply(x, m, device)
        point = raw[0, :50]
        priority = priced(raw, m["median"])[0]
        table = pd.DataFrame(
            dict(
                pathway=m["names"],
                imputed_raw_ES=m["mu"] + m["sd"] * point,
                imputed_train_z=point,
                relative_risk_score=raw[0, 50:],
                priority_rank=np.argsort(np.argsort(priority, kind="stable"), kind="stable") + 1,
            )
        )
    table.to_csv(out, index=False)
    print("Recorded 50 imputed values. Scores are for research only, not calibrated confidence.")
    print("seconds", round(perf_counter() - t, 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["kernel-check", "compile", "check", "infer"])
    p.add_argument("--root", default=Path("private"), type=Path)
    p.add_argument("--model", default=Path("private/readout.npz"), type=Path)
    p.add_argument("--slides", type=Path, nargs="+")
    p.add_argument("--out", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.mode == "kernel-check":
        check_kernel(args.root)
    elif args.mode == "compile":
        compile_readout(args.root, args.model, args.device)
        verify(args.root, args.model, args.device)
    elif args.mode == "check":
        verify(args.root, args.model, args.device)
    else:
        if not args.slides or not args.out:
            p.error("Supply --slides for one case and a private --out CSV path")
        infer(args.model, args.slides, args.out, args.device)
