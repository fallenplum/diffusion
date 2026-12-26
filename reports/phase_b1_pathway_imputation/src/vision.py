"""Slide-local feature maps. No labels, cohort normalization or target adaptation.

The external option retains only query-to-reference inner products and query
squared norms. All features must remain in the private workspace.
"""

import argparse
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import h5py
import torch

PERM_SEEDS = (381, 743, 1225, 2207, 4099)
PRIMARY = ("bag", "adj", "morph", "lap", "perm1")
ANCILLARY = ("perm2", "perm3", "perm4", "perm5", "bag512")
BASIC = ("mean", "sd", "grid", "mean512", "sd512")


def edges(xy, step):
    """Undirected positive-axis edges. No flooring across offset tile grids."""
    xy = xy.astype(np.int64)
    xy -= xy.min(0)
    stride = xy[:, 1].max() + int(step) + 1
    codes = xy[:, 0] * stride + xy[:, 1]
    order = codes.argsort()
    s = codes[order]
    out = []
    for off in (int(step), int(step) * stride):
        j = np.minimum(len(codes) - 1, np.searchsorted(s, codes + off))
        i = np.flatnonzero(s[j] == codes + off)
        out.append((i, order[j[i]]))
    return np.hstack(out)


def permutation(degree, seed):
    """Permute the assignment of appearances to coordinates at fixed degree."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(degree))
    for k in np.unique(degree):
        g = np.flatnonzero(degree == k)
        idx[g] = rng.permutation(g)
    return idx


def appearance(x, k=8):
    """Average the k nearest other same-slide tiles, in bounded memory."""
    norm = x.square().sum(1)
    m = torch.empty_like(x)
    for j in range(0, len(x), 512):
        q = x[j : j + 512]
        cost = norm[None] - 2 * (q @ x.T)
        cost[:, j : j + len(q)].fill_diagonal_(torch.inf)
        idx = cost.topk(min(k, len(x) - 1), largest=False).indices
        m[j : j + len(q)] = x[idx].mean(1)
    return m


def laplacian(x, u, v):
    d = x[u] - x[v]
    r = torch.zeros_like(x)
    r.index_add_(0, u, d)
    r.index_add_(0, v, -d)
    return r


def pack_matrix(z, method, upper):
    """Unit-average eigenvalue, spectral transform, isometric upper triangle."""
    c = z.T @ z
    c = c / c.diagonal().mean().clamp_min(1.0e-12)
    eig, V = torch.linalg.eigh(c)
    eig = eig.clamp_min(1.0e-7)
    d = eig.sqrt() if method == "sqrt" else (eig + 0.15).log()
    t = (V * d[None]) @ V.T
    a, b, w = upper
    return t[a, b] * w


def sample_indices(lens, total, patient, seed=37):
    rng = np.random.default_rng(seed * 1000 + int(patient))
    for n, subset in zip(lens, np.array_split(np.arange(total), len(lens))):
        runs = (len(subset) + n - 1) // n
        yield np.concatenate([rng.permutation(n) for _ in range(runs)])[: len(subset)]


class Slides:
    def __init__(self, handle, offset=0):
        self.h = handle
        self.p = handle["patient"][:]
        self.start = handle["start"][:]
        self.step = handle["step"][:]
        self.offset = offset
        self.dim = handle["x"].shape[1]
        self.n = int(self.p.max()) + 1
        self.lookup = [np.flatnonzero(self.p == i) for i in range(self.n)]

    def get(self, j):
        return self.h["x"][self.start[j] : self.start[j + 1]]

    def lengths(self, ids):
        return self.start[ids + 1] - self.start[ids]

    def sample(self, i, total, seed=37):
        js = self.lookup[i]
        return np.concatenate(
            [self.get(j)[pick] for j, pick in zip(js, sample_indices(self.lengths(js), total, i, seed))]
        )


def upper_triangle(width, device):
    a, b = torch.triu_indices(width, width, device=device)
    return a, b, torch.where(a == b, 1.0, 2.0**0.5)


def fields(z, a, b, deg, serial, want):
    if "bag" in want:
        yield "bag", z
    if "lap" in want:
        yield "lap", laplacian(z, a, b)
    if not any(n in {"adj", "morph"} or n.startswith("perm") for n in want):
        return
    m = appearance(z)
    if "morph" in want:
        yield "morph", m - m.mean(0)
    if "adj" in want:
        yield "adj", laplacian(m, a, b)
    for j, seed in enumerate(PERM_SEEDS, 1):
        key = "perm" + str(j)
        if key in want:
            p = torch.as_tensor(permutation(deg, seed + serial), device=z.device)
            yield key, laplacian(m, p[a], p[b])


def embed(slides, patients, method, want, device, upper, clock):
    """Compute each graph on one slide. Give slides identical weight per patient."""
    n = len(patients)
    dims = {"mean": slides.dim, "sd": slides.dim, "grid": 6, "mean512": slides.dim, "sd512": slides.dim}
    out = {name: torch.zeros((n, dims.get(name, len(upper[0]))), dtype=torch.float32) for name in want}
    for row, i in enumerate(patients):
        js = slides.lookup[i]
        picks = sample_indices(slides.lengths(js), 512, i)
        for j, sub in zip(js, picks):
            h = slides.h
            xy = h["xy"][slides.start[j] : slides.start[j + 1]]
            u, v = edges(xy, int(slides.step[j]))
            if len(u) == 0:
                raise ValueError("No physical edge for this slide")
            deg = np.bincount(np.r_[u, v], minlength=len(xy))
            a, b = [torch.as_tensor(g, device=device) for g in (u, v)]
            x = torch.as_tensor(slides.get(j), device=device, dtype=torch.float32)

            def add(key, value):
                out[key][row] += value.cpu() / len(js)

            if "grid" in want:
                prop = np.bincount(deg, minlength=5) / len(deg)
                add("grid", torch.tensor(np.r_[np.log(len(deg)), prop], dtype=torch.float32))
            for name in ["mean", "sd"]:
                if name in want:
                    add(name, torch.as_tensor(h[name][j]))
            if any(q.endswith("512") for q in want):
                small = x[sub]
                if "mean512" in want:
                    add("mean512", small.mean(0))
                if "sd512" in want:
                    add("sd512", small.std(0, correction=0))
                if "bag512" in want:
                    add("bag512", pack_matrix(small - small.mean(0), method, upper))
            for name, field in fields(x - x.mean(0), a, b, deg, slides.offset + j, want):
                add(name, pack_matrix(field, method, upper))
            if j % 100 == 0:
                print("slide", slides.offset + j, "elapsed_s", round(perf_counter() - clock, 2), flush=True)
    return out


def product(q, a, device):
    """Chunked feature contraction. Only return patient-by-patient values."""
    cross = torch.zeros((len(q), len(a)), device=device, dtype=torch.float64)
    for i in range(0, q.size(1), 65536):
        x = q[:, i : i + 65536].to(device)
        y = x if a is q else a[:, i : i + 65536].to(device)
        cross += (x @ y.T).double()
    return cross.cpu().numpy()


@torch.no_grad()
def extract(args):
    device = args.device
    start = perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    wanted = args.fields if args.fields else list(PRIMARY + BASIC + (ANCILLARY if not args.external else ()))
    method = args.method or ("sqrt" if args.encoder == "uni" else "log")
    root = args.root

    def open_set(folder, offset):
        handle = handles.enter_context(h5py.File(folder / (args.encoder + ".h5"), "r"))
        return Slides(handle, offset)

    with ExitStack() as handles:
        train = open_set(root, 0)
        upper = upper_triangle(train.dim, device)
        ids = np.arange(train.n)
        if args.development:
            with np.load(root / "meta.npz") as z:
                ids = ids[z["fold"] != 5]
        result = {}
        if args.external:
            if args.encoder != "uni" or args.development:
                raise ValueError("External inference needs the full reference cohort and UNI2-h")
            query = open_set(root / "coad", len(train.p))
            images = embed(query, np.arange(query.n), method, wanted, device, upper, start)
            for name, x in images.items():
                result[name] = np.empty((query.n, train.n), dtype=float)
                result[name + "_diag"] = torch.cat([t.square().sum(1) for t in x.split(8)]).numpy()
            for offset in range(0, train.n, args.chunk):
                part = ids[offset : offset + args.chunk]
                ref = embed(train, part, method, wanted, device, upper, start)
                for name, x in images.items():
                    result[name][:, part] = product(x, ref.pop(name), device)
        else:
            images = embed(train, ids, method, wanted, device, upper, start)
            extra = {}
            if args.encoder == "uni" and not args.development:
                query = open_set(root / "extension", len(train.p))
                extra = embed(query, np.arange(query.n), method, wanted, device, upper, start)
            for name in list(images):
                x = images.pop(name)
                if extra:
                    x = torch.cat([x, extra.pop(name)])
                gram = product(x, x, device)
                result[name] = (gram + gram.T) * 0.5
    np.savez(args.out, **result)
    mem = torch.cuda.max_memory_allocated() / 2**20 if device.startswith("cuda") else 0
    print(
        args.encoder,
        method,
        wanted,
        "total seconds",
        round(perf_counter() - start, 2),
        "peak allocated GPU MiB",
        round(mem),
        flush=True,
    )


def check():
    # Two grids with different origins and one gap.
    xy = np.array([[1, 1], [2, 2], [3, 1], [1, 3], [4, 2], [1, 7], [3, 3]])
    a, b = edges(xy, 2)
    expected = {
        tuple(sorted((i, j))) for i in range(len(xy)) for j in range(i) if tuple(sorted(abs(xy[i] - xy[j]))) == (0, 2)
    }
    assert {tuple(sorted(row)) for row in zip(a, b)} == expected
    deg = np.bincount(np.r_[a, b], minlength=len(xy))
    np.testing.assert_array_equal(deg[permutation(deg, 37)], deg)
    torch.manual_seed(5)
    x = torch.randn(len(xy), 4)
    L = np.diag(deg).astype(float)
    L[a, b] = -1
    L[b, a] = -1
    np.testing.assert_allclose(
        laplacian(x, torch.tensor(a), torch.tensor(b)).numpy(), L @ x.numpy(), rtol=1e-6, atol=1e-6
    )
    z = pack_matrix(x, "sqrt", upper_triangle(4, "cpu"))
    np.testing.assert_allclose(z @ z, 4.0, rtol=1e-5)
    print("Offset lattice, degree intervention, Laplacian and matrix vectorization agree.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=Path("private"), type=Path)
    p.add_argument("--encoder", choices=["uni", "conch"], default="uni")
    p.add_argument("--out", type=Path)
    p.add_argument("--method", choices=["sqrt", "log"])
    p.add_argument("--fields", nargs="+", choices=PRIMARY + BASIC + ANCILLARY)
    p.add_argument("--external", action="store_true")
    p.add_argument("--development", action="store_true")
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        check()
    elif not args.out:
        p.error("--out is required")
    else:
        extract(args)
