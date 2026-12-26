"""Development-only RNA-guided attention control using the same training rank kernel.

The WSI-only and rank-guided paths share values, attention and regression heads.
This is a matched control inspired by the reconstruction and consistency idea in
PathLUPI, not its architecture, gene panels, classification tasks or checkpoints.
No fifth-fold, extra or external cases. One aggregate output, no saved weights.
"""

from pathlib import Path
from time import perf_counter
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import GroupKFold

from baselines import coordinates
from model import combine, submatrix, normalize, train_targets, fit, molecular
from splits import score, SEEDS

EPOCHS = (8, 16, 32)
ARMS = ("image", "reconstruct", "guided")


class GuidedAttention(nn.Module):
    def __init__(self, dim, rank_dim, width=128):
        super().__init__()
        self.tiles = nn.Sequential(nn.Linear(dim, width), nn.GELU(), nn.Dropout(0.15))

        def generator():
            return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 50 * width))

        self.image = generator()
        self.teacher = nn.Sequential(nn.Linear(rank_dim, width), generator())
        self.tokens = nn.Parameter(torch.randn(50, width) * 0.1)
        self.keys = nn.Linear(width, width)
        self.values = nn.Linear(width, width)
        self.gate = nn.Sequential(nn.Linear(width, 64), nn.Tanh(), nn.Linear(64, 1))
        self.head = nn.Linear(width, 50)
        self.rebuild = nn.Linear(width, rank_dim)

    def attend(self, query, k, v):
        q = query.unflatten(-1, self.tokens.shape) + self.tokens
        q = q.unflatten(-1, (4, -1)).transpose(1, 2)
        logits = q @ k.transpose(-1, -2) / q.size(-1) ** 0.5
        tokens = (logits.softmax(-1) @ v).transpose(1, 2).flatten(-2)
        w = self.gate(tokens).softmax(1)
        feature = (tokens * w).sum(1)
        return self.head(feature), feature, logits.mean(1)

    def image_path(self, x):
        u = self.tiles(x)
        k = self.keys(u).unflatten(-1, (4, -1)).transpose(1, 2)
        v = self.values(u).unflatten(-1, (4, -1)).transpose(1, 2)
        pred, feature, att = self.attend(self.image(u.mean(1)), k, v)
        return pred, feature, att, k, v

    def forward(self, x, A):
        """Images and section-to-patient weights only."""
        return A @ self.image_path(x)[0]

    def objective(self, x, A, y, z, arm):
        p, h, w, k, v = self.image_path(x)
        loss = F.mse_loss(A @ p, y)
        if arm == "image":
            return loss
        recovered = self.rebuild(A @ h)
        aux = F.l1_loss(recovered, z) + (1 - F.cosine_similarity(recovered, z)).square().mean()
        if arm == "guided":
            # Only training sections have privileged queries. Values always come from tiles.
            qs = self.teacher(z)[A.argmax(0)]
            t, g, r = self.attend(qs, k, v)
            loss = 0.5 * (loss + F.mse_loss(A @ t, y))
            aux = aux + F.l1_loss(A @ h, A @ g) + F.l1_loss(w, r)
        return loss + 0.1 * aux


def batches(ids, sections, device):
    for i in range(0, len(ids), 16):
        groups = [sections[j] for j in ids[i : i + 16]]
        size = np.array(list(map(len, groups)))
        A = np.zeros((len(size), size.sum()), dtype="f")
        A[np.repeat(np.arange(len(size)), size), np.arange(size.sum())] = 1 / np.repeat(size, size)
        yield torch.as_tensor(np.concatenate(groups), device=device), torch.as_tensor(A, device=device)


def train(x, sections, a, b, y, z, arm, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = GuidedAttention(x.size(-1), z.shape[1]).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0002, weight_decay=0.01)
    yt, zt = [torch.as_tensor(u, device=x.device, dtype=torch.float32) for u in (y, z)]
    out = {}
    test = list(batches(b, sections, x.device))
    for e in range(1, max(EPOCHS) + 1):
        net.train()
        ix = rng.permutation(len(a))
        order = torch.as_tensor(ix, device=x.device)
        for i, (j, A) in enumerate(batches(a[ix], sections, x.device)):
            row = order[16 * i : 16 * (i + 1)]
            opt.zero_grad(set_to_none=True)
            loss = net.objective(x[j], A, yt[row], zt[row], arm)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        if e in EPOCHS:
            net.eval()
            with torch.no_grad():
                out[e] = torch.cat([net(x[j], A) for j, A in test]).cpu().numpy()
    return out


def execute(args):
    start = perf_counter()
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    root = args.root
    with np.load(root / "meta.npz") as z:
        keep = np.flatnonzero(z["fold"] != 5)
        assert len(keep) == 410
        Y, S, hist = [z[k][keep] for k in ("y", "site", "fold")]
    with np.load(root / "clusters.npz") as c:
        select = np.flatnonzero(np.isin(c["pt"], keep))
        patient = c["pt"][select]
        bank = torch.as_tensor(c["x"][select], device=device, dtype=torch.float32)
    sections = [np.flatnonzero(patient == j) for j in keep]
    assert all(map(len, sections))
    with np.load(root / "coad/rna_kernel.npz") as z:
        R = z["original"][np.ix_(keep, keep)]
    with np.load(root / "uni_kernels.npz") as z:
        K = [z[k][np.ix_(keep, keep)] for k in ("bag", "adj")]
    table = []
    for scheme in ("patient", "source"):
        cv = (
            [(np.flatnonzero(hist != j), np.flatnonzero(hist == j)) for j in range(1, 5)]
            if scheme == "patient"
            else list(GroupKFold(4).split(Y, groups=S))
        )
        results = defaultdict(lambda: np.full(Y.shape, np.nan))
        truth = np.full(Y.shape, np.nan)
        for fold, (a, b) in enumerate(cv, 1):
            group = torch.as_tensor(np.concatenate([sections[i] for i in a]), device=device)
            tr = bank[group]
            x = (bank - tr.mean((0, 1))) / tr.std((0, 1), correction=0).clamp_min(0.001)
            y, m, s = train_targets(Y[a])
            g = normalize(R[np.ix_(a, a)])
            z = coordinates(g)
            z *= np.sqrt(z.shape[1])
            f = fit(combine(*(submatrix(k, a, b) for k in K)), y)
            results["Direct", 0, "single"][b] = f.h @ y
            results["Contrast", 0, "single"][b] = molecular(f, y, S[a], g)
            for arm in ARMS:
                estimates = []
                for seed in SEEDS:
                    row = train(x, sections, a, b, y, z, arm, seed + fold)
                    estimates.append(row)
                    for epoch, pred in row.items():
                        results[arm, epoch, str(seed)][b] = pred
                for epoch in EPOCHS:
                    results[arm, epoch, "ensemble"][b] = np.mean([r[epoch].astype(float) for r in estimates], axis=0)
                print(scheme, fold, arm, "elapsed", round(perf_counter() - start, 1), flush=True)
            truth[b] = (Y[b] - m) / s
        for (arm, e, seed), pred in results.items():
            assert np.isfinite(pred).all() and np.isfinite(truth).all()
            for level, rows in [(0, np.arange(len(Y)))] + [(j + 1, b) for j, (_, b) in enumerate(cv)]:
                mse, mae, pcc = score(truth[rows], pred[rows])
                table.append(
                    dict(
                        split=scheme,
                        fold=level,
                        method=arm,
                        epochs=e,
                        seed=seed,
                        n=len(rows),
                        mse=mse,
                        mae=mae,
                        pcc=pcc,
                    )
                )
    df = pd.DataFrame(table)
    df.to_csv(args.out, index=False, float_format="%.10g")
    print(df[(df.fold == 0) & df.seed.isin(["single", "ensemble"])].round(5).to_string(index=False))
    print(
        "seconds",
        round(perf_counter() - start, 2),
        "peak allocated MiB",
        round(torch.cuda.max_memory_allocated() / 2**20),
    )


def check():
    torch.manual_seed(650)
    model = GuidedAttention(7, 6, width=16)
    x = torch.randn(5, 12, 7)
    y = torch.randn(3, 50)
    z = torch.randn(3, 6)
    A = torch.tensor([[1.0, 0, 0, 0, 0], [0, 0.5, 0.5, 0, 0], [0, 0, 0, 0.5, 0.5]])
    for key in ARMS:
        model.zero_grad(set_to_none=True)
        model.objective(x, A, y, z, key).backward()
        assert (next(model.teacher.parameters()).grad is not None) == (key == "guided")
        assert (model.rebuild.weight.grad is not None) == (key != "image")
    model.eval()
    p = model(x, A)
    np.testing.assert_allclose(p.detach(), (A @ model(x, torch.eye(5))).detach(), atol=1e-6)
    print("Training branches and patient averaging agree.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("private"))
    p.add_argument("--out", type=Path, default=Path("results/guidance.csv"))
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        check()
    else:
        execute(args)
