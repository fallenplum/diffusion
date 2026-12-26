"""Matched controls adapted to UNI2-h and standardized 50-output regression.

No external weights or downloads. See README for differences from each paper.
"""

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import softmax
from model import normalize, fit


@torch.no_grad()
def histokernel(x, sigmas=(5.0, 10.0, 20.0), batch=8):
    """Tile kernel means, HistoKernel Eqs. 4-5. One fixed size bag per patient."""
    n, t, d = x.shape
    xx = x.reshape(-1, d).float()
    norm = xx.square().sum(1)
    out = torch.zeros((len(sigmas), n, n), device=x.device)
    for a in range(0, n, batch):
        i = slice(a, min(n, a + batch))
        u = slice(a * t, i.stop * t)
        for b in range(a, n, batch):
            j = slice(b, min(n, b + batch))
            v = slice(b * t, j.stop * t)
            # Compute each unordered bag pair once. Keep all within-bag diagonals.
            dsq = (xx[u] @ xx[v].T).mul_(-2)
            dsq.add_(norm[u, None]).add_(norm[None, v]).clamp_(min=0)
            for k, s in enumerate(sigmas):
                sim = dsq.mul(-0.25 / s**2).exp_().reshape(i.stop - a, t, j.stop - b, t).mean((1, 3))
                out[k, i, j] = sim
                if a != b:
                    out[k, j, i] = sim.T
    return {f"mmd{int(s)}": 0.5 * (M + M.T) for s, M in zip(sigmas, out.double().cpu().numpy())}


@torch.no_grad()
def centers(hfile, keep=None, k=100, iters=25, seed=113, device="cuda"):
    # Independent k-means for each whole slide. No common codebook.
    with h5py.File(hfile) as h:
        p, s = h["patient"][:], h["start"][:]
        keep = np.ones(p.max() + 1, bool) if keep is None else keep
        order = np.cumsum(keep) - 1
        obs = []
        idx = []
        quality = []
        gen = torch.Generator(device=device).manual_seed(seed)
        for si, j in enumerate(p):
            if not keep[j]:
                continue
            z = torch.as_tensor(h["x"][s[si] : s[si + 1]], device=device, dtype=torch.float32)
            assert len(z) >= k
            q = z[torch.randperm(len(z), generator=gen, device=device)[:k]]
            for _ in range(iters):
                cost = q.square().sum(1)[None] - 2 * z @ q.T
                group = cost.argmin(1)
                total = torch.zeros_like(q).index_add_(0, group, z)
                count = torch.zeros((k, 1), device=device).index_add_(0, group, torch.ones((len(z), 1), device=device))
                q = torch.where(count > 0, total / count.clamp_min(1), q)
            obs.append(q)
            idx.append(order[j])
            quality.append(((z - q[group]).square().sum(1)).mean())
    print("clusters", len(obs), "mean distortion", round(torch.stack(quality).mean().item(), 3), flush=True)
    return torch.stack(obs), np.array(idx)


class SummaryBlock(nn.Module):
    """Vectorized independent local and global heads following SEQUOIA's ViS."""

    def __init__(self, dim, heads=16, width=64):
        super().__init__()
        self.h = heads
        self.d = width
        self.local = nn.Linear(dim, heads * width)
        self.context = nn.Linear(dim, heads * width)
        self.gain = nn.Parameter(torch.ones(2, heads, width))
        self.bias = nn.Parameter(torch.zeros(2, heads, width))
        self.combine = nn.Parameter(torch.empty(heads, 2 * width, width))
        self.offset = nn.Parameter(torch.zeros(heads, width))
        nn.init.uniform_(self.combine, -((2 * width) ** -0.5), (2 * width) ** -0.5)
        self.project = nn.Linear(heads * width, dim)
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def norm(self, x, i):
        z = F.layer_norm(x.unflatten(-1, (self.h, self.d)), (self.d,))
        return F.gelu(z * self.gain[i] + self.bias[i])

    def forward(self, x):
        u = self.norm(self.local(x), 0)
        v = self.norm(self.context(x.mean(1, keepdim=True)), 1)
        # Equivalent to concatenation and a separate affine map per head.
        r = torch.einsum("bthd,hde->bthe", u, self.combine[:, : self.d])
        s = torch.einsum("bthd,hde->bthe", v, self.combine[:, self.d :])
        x = x + self.project(F.gelu(r + s + self.offset).flatten(2))
        return x + self.mlp(x)


class SummaryMixer(nn.Module):
    def __init__(self, dim, depth=6, heads=16, width=64):
        super().__init__()
        self.position = nn.Parameter(torch.randn(100, dim))
        self.blocks = nn.Sequential(*(SummaryBlock(dim, heads, width) for i in range(depth)))
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 50))

    def forward(self, x):
        return self.out(self.blocks(x + self.position).mean(1))


def summary_predict(x, pt, y, a, b, seed, lr=2.0e-5, epochs=(3,), batch=16, depth=6, heads=16):
    """Subject-level aggregation across slides for both training and scoring."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = x.device
    model = SummaryMixer(x.size(-1), depth, heads).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    y = torch.as_tensor(y, device=device, dtype=torch.float32)
    mapping = [np.flatnonzero(pt == i) for i in range(int(pt.max()) + 1)]
    outs = {}

    def read(ids):
        slides = [mapping[i] for i in ids]
        n = np.array(list(map(len, slides)))
        select = torch.as_tensor(np.concatenate(slides), device=device)
        use = torch.as_tensor(np.repeat(np.arange(len(ids)), n), device=device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = model(x[select]).float()
        return (
            pred.new_zeros(len(ids), y.shape[1]).index_add_(0, use, pred) / torch.as_tensor(n, device=device)[:, None]
        )

    for e in range(1, max(epochs) + 1):
        model.train()
        order = rng.permutation(len(a))
        for q in range(0, len(a), batch):
            part = order[q : q + batch]
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(read(a[part]), y[part])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        if e in epochs:
            model.eval()
            with torch.no_grad():
                outs[e] = torch.cat([read(b[i : i + batch]) for i in range(0, len(b), batch)]).cpu().numpy()
    return outs


class MIL(nn.Module):
    def __init__(self, d, mode, width=128, outputs=50):
        super().__init__()
        self.mode = mode
        self.stem = nn.Sequential(nn.Linear(d, width), nn.GELU(), nn.Dropout(0.15))
        if mode in ["attn", "var", "query"]:
            self.U = nn.Linear(width, 64)
            self.V = nn.Linear(width, 64)
            self.att = nn.Linear(64, outputs if mode == "query" else 1, bias=False)
        self.pred = nn.Linear(width * (2 if mode == "var" else 1), outputs)
        self.drop = nn.Dropout(0.25)

    def forward(self, x):
        h = self.stem(x)
        if self.mode == "mean":
            return self.pred(self.drop(h.mean(1)))
        if self.mode == "top":
            # Variable top-k inspired by HE2RNA, signed standardized targets.
            v = self.pred(h)
            ns = [max(1, h.shape[1] // f) for f in [16, 8, 4, 2, 1]]
            if self.training:
                return v.topk(int(np.random.choice(ns)), dim=1).values.mean(1)
            v = v.sort(dim=1, descending=True).values
            return torch.stack([v[:, :k].mean(1) for k in ns]).mean(0)
        a = self.att(self.U(h).tanh() * self.V(h).sigmoid()).softmax(1)
        if self.mode == "query":
            return (a * self.pred(h)).sum(1)
        avg = (a * h).sum(1)
        if self.mode == "var":
            var = (a * (h - avg[:, None]).square()).sum(1)
            avg = torch.cat((avg, (var + 1e-5).sqrt()), 1)
        return self.pred(self.drop(avg))


class Bags:
    """All tiles on host. One independent sample per patient per training epoch."""

    def __init__(self, files):
        self.mean = []
        self.second = []
        self.features = []
        self.slides = []
        for file in files:
            with h5py.File(file, "r") as h:
                x = h["x"][:]
                self.features.append(x)
                p, s = h["patient"][:], h["start"][:]
                mu = h["mean"][:]
                msq = h["sd"][:] ** 2 + mu**2
                for i in range(int(p.max()) + 1):
                    js = np.flatnonzero(p == i)
                    self.slides.append([x[s[j] : s[j + 1]] for j in js])
                    self.mean.append(mu[js].mean(0))
                    self.second.append(msq[js].mean(0))
        self.mean = np.asarray(self.mean)
        self.second = np.asarray(self.second)

    def sample(self, ids, size, rng):
        data = np.empty((len(ids), size, self.mean.shape[-1]), dtype=np.float16)
        for j, i in enumerate(ids):
            group = self.slides[i]
            for slide, target in zip(group, np.array_split(data[j], len(group))):
                n = len(slide)
                if n >= len(target):
                    target[:] = slide[rng.choice(n, size=len(target), replace=False)]
                else:
                    order = np.concatenate([rng.permutation(n) for _ in range((len(target) + n - 1) // n)])
                    target[:] = slide[order[: len(target)]]
        return data


def multiple_instance(bags, y, a, b, mode, seed, lr=0.0002, epochs=(16,), batch=32, size=1024, device="cuda"):
    """Train on changing slide-balanced samples. Test all tiles with equal slide weights."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = MIL(bags.mean.shape[-1], mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    yt = torch.as_tensor(y, dtype=torch.float32, device=device)
    m = bags.mean[a].mean(0)
    sd = np.sqrt((bags.second[a].mean(0) - m * m).clip(min=1.0e-6))
    mu, scale = [torch.as_tensor(u, device=device) for u in (m, sd)]

    def standardized(x):
        return (torch.from_numpy(x).to(device, dtype=torch.float32) - mu) / scale

    def read(i):
        return torch.stack([model(standardized(t)[None])[0] for t in bags.slides[i]]).mean(0)

    out = {}
    for e in range(1, max(epochs) + 1):
        model.train()
        order = rng.permutation(len(a))
        for j in range(0, len(a), batch):
            part = order[j : j + batch]
            opt.zero_grad(set_to_none=True)
            x = standardized(bags.sample(a[part], size, rng))
            loss = F.mse_loss(model(x), yt[part])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        if e in epochs:
            model.eval()
            with torch.no_grad():
                out[e] = torch.stack([read(i) for i in b]).cpu().numpy()
    return out


def coordinates(g, k=None):
    """Reproduce training inner products. Project tests on this training span."""
    d, u = np.linalg.eigh(g)
    keep = d > max(1.0e-8, d[-1] * 1.0e-7)
    u = u[:, keep][:, ::-1]
    sd = np.sqrt(d[keep][::-1])
    x = u * sd
    if k is None:
        return x
    return x, k @ (u / sd)


def retrieve(test, train, y):
    a = test / np.maximum(np.linalg.norm(test, axis=1, keepdims=True), 1e-9)
    b = train / np.maximum(np.linalg.norm(train, axis=1, keepdims=True), 1e-9)
    distance = np.maximum(1 - a @ b.T, 1.0e-7)
    top = np.argsort(distance, axis=1)[:, :5]
    w = 1 / np.take_along_axis(distance, top, axis=1)
    return {
        "knn": (y[top] * (w / w.sum(1, keepdims=True))[:, :, None]).sum(1),
        "soft": softmax(-distance / 0.1, axis=1) @ y,
    }


def bridge(view, y, r):
    """Predict the available training rank coordinates via the image ridge."""
    z = coordinates(r)
    m = fit(view, z)
    x0 = m.h @ z
    out = retrieve(x0, z, y)
    a, b = m.deletion() @ z, x0
    out["ridge"] = fit(normalize(a @ a.T, b @ a.T), y).h @ y
    return out


class Project(nn.Module):
    def __init__(self, dim, width=512):
        super().__init__()
        self.in_proj = nn.Linear(dim, width, bias=False)
        self.res = nn.Sequential(nn.LayerNorm(width), nn.GELU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        z = self.in_proj(x)
        return F.normalize(self.norm(z + self.res(z)), dim=1)


def train_align(view, y, r, category, seed, epochs=(10, 25, 50, 100), eta=0.15, device="cuda", width=512, batch=256):
    """Label term uses COAD / READ in the training rows only."""
    x, t = coordinates(*view)
    z = coordinates(r)
    n = len(y)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    vision = Project(x.shape[1], width).to(device)
    rna = Project(z.shape[1], width).to(device)

    def tensor(a):
        return torch.as_tensor(a, device=device, dtype=torch.float32)

    x, t, z = map(tensor, [x * np.sqrt(n), t * np.sqrt(n), z * np.sqrt(n)])
    opt = torch.optim.AdamW(list(vision.parameters()) + list(rna.parameters()), lr=0.0003, weight_decay=0.01)
    labels = tensor(category.astype(float))
    out = {}
    for e in range(1, max(epochs) + 1):
        order = rng.permutation(n)
        for start in range(0, n, batch):
            idx = order[start : start + batch]
            if len(idx) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            logit = vision(x[idx]) @ rna(z[idx]).T / 0.07
            l = labels[idx]
            same = (l[:, None] == l).float()
            goal = (1 - eta) * torch.eye(len(idx), device=device) + eta * same / same.sum(1, keepdim=True)
            loss = (F.cross_entropy(logit, goal) + F.cross_entropy(logit.T, goal)) / 2
            loss.backward()
            opt.step()
        if e in epochs:
            with torch.no_grad():
                p = vision(t).cpu().double().numpy()
                q = rna(z).cpu().double().numpy()
                source = vision(x).cpu().double().numpy()
            pred = retrieve(p, q, y)
            pred["ridge"] = fit(normalize(source @ source.T, p @ source.T), y).h @ y
            out[e] = pred
    return out
