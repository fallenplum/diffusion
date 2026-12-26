"""Precompute neural control inputs or fit one baseline across all prespecified splits.

With --develop only historical folds 1 to 4 are used, with no predictions saved.
Full runs write one private archive per method, never per epoch, seed or fold.
"""

from pathlib import Path
import argparse
from time import perf_counter
from collections import defaultdict

import h5py
import numpy as np
import torch

from baselines import Bags, centers, histokernel, multiple_instance, summary_predict, train_align
from splits import SEEDS, NUM, splits, inputs, split_targets, Library, score
from vision import Slides


EPOCHS = {"mean": 16, "attn": 16, "var": 16, "query": 16, "top": 32, "summary": 3, "compact": 6}
RATES = {"summary": 0.00002, "compact": 0.00005}
INPUTS = ("mmd", "clusters")


def precompute(root, files, mode):
    if mode == "mmd":
        blocks = []
        for file in files:
            with h5py.File(file, "r") as h:
                slides = Slides(h)
                x = torch.empty((slides.n, 512, slides.dim), dtype=torch.float16, device="cuda")
                for i in range(slides.n):
                    x[i].copy_(torch.from_numpy(slides.sample(i, 512)))
                blocks.append(x)
        x = torch.cat(blocks)
        del blocks
        print("MMD input", tuple(x.shape), flush=True)
        result = histokernel(x)
    elif mode == "clusters":
        features = []
        pt = []
        offset = 0
        for file in files:
            x, mapping = centers(file)
            features.append(x.half().cpu().numpy())
            pt.append(mapping + offset)
            offset += int(mapping.max()) + 1
        result = dict(x=np.concatenate(features), pt=np.concatenate(pt))
    np.savez(root / (mode + ".npz"), **result)


def rescale_centers(x, pt, a):
    rows = torch.as_tensor(np.flatnonzero(np.isin(pt, a)), device=x.device)
    m = x[rows].mean((0, 1))
    return (x - m) / x[rows].std((0, 1), correction=0).clamp_min(0.001)


def run(args):
    root = args.root
    files = [root / "uni.h5", root / "extension/uni.h5"]
    start = perf_counter()
    mode = args.mode
    torch.backends.cuda.matmul.allow_tf32 = False
    if mode in INPUTS:
        precompute(root, files, mode)
        print(
            "seconds",
            round(perf_counter() - start, 2),
            "peak allocated MiB",
            round(torch.cuda.max_memory_allocated() / 2**20),
            flush=True,
        )
        return
    ext = mode == "alignment" and not args.develop
    meta = inputs(root, external=ext)
    if mode == "alignment":
        bank = Library(root, "uni", external=ext, only=("bag", "adj"))
    elif mode in ("summary", "compact"):
        with np.load(root / "clusters.npz") as z:
            x = torch.as_tensor(z["x"], device="cuda", dtype=torch.float32)
            pt = z["pt"]
    else:
        bags = Bags(files[:1] if args.develop else files)
    prep = perf_counter() - start
    schemes = ["development"] if args.develop else ["history", "site", "extra"] + (["external"] if ext else [])
    seeds = SEEDS[:1] if args.develop else SEEDS
    torch.backends.cuda.matmul.allow_tf32 = mode != "alignment"
    out = {}
    truth = np.zeros_like(meta["y"])
    times = defaultdict(float)
    print(mode, "data load seconds", round(prep, 2), flush=True)
    for split in splits(meta, schemes):
        t0 = perf_counter()
        a, b = split.a, split.b
        y, mu, sd, r = split_targets(meta, split)
        if args.develop:
            truth[b] = (meta["y"][b] - mu) / sd
        if mode in ("summary", "compact"):
            if args.raw_centers:
                xc = x
            else:
                xc = rescale_centers(x, pt, a)
        lr = args.lr or RATES.get(mode, 0.0002)
        for j, base in enumerate(seeds):
            seed = base + split.number
            pred = {}
            if mode == "alignment":
                v = bank.mix(a, b)
                for weight, epochs, label in [(0.0, (100,), "Align"), (0.15, (10,), "AlignType")]:
                    seq = train_align(v, y, r, meta["rect"][a], seed, epochs=epochs, eta=weight)
                    pred.update({label + "_" + k: q for k, q in seq[epochs[0]].items()})
            else:
                epochs = (EPOCHS[mode],)
                if mode in ("summary", "compact"):
                    if args.develop:
                        epochs = (1, 3, 6, 10)
                    depth, heads = (6, 16) if mode == "summary" else (2, 4)
                    seq = summary_predict(xc, pt, y, a, b, seed, lr, epochs, depth=depth, heads=heads)
                else:
                    if args.develop:
                        epochs = (8, 16, 24, 32)
                    seq = multiple_instance(bags, y, a, b, mode, seed, lr, epochs)
                for e, q in seq.items():
                    pred[mode + ("_" + str(e) if args.develop else "")] = q
            for key, z in pred.items():
                name = split.name + "__" + key
                if name not in out:
                    out[name] = np.full((len(seeds), NUM[split.name], 50), np.nan, dtype="f")
                out[name][j, split.rows] = z
        times[split.name] += perf_counter() - t0
        print(mode, split.name, split.number, "elapsed_s", round(perf_counter() - start, 2), flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**20
    total = perf_counter() - start
    if args.develop:
        rows = meta["fold"] != 5
        for key, z in out.items():
            print(key, np.round(score(truth[rows], z.mean(0)[rows]), 5), flush=True)
    else:
        if any(not np.isfinite(v).all() for v in out.values()):
            raise ValueError("Incomplete predictions")
        output = root / "runs"
        output.mkdir(exist_ok=True)
        np.savez(
            output / (mode + ".npz"),
            **out,
            seeds=np.array(seeds),
            peak=peak,
            seconds=total,
            **{"time_" + key: val for key, val in times.items()},
        )
    print("seconds", round(total, 2), "peak allocated MiB", round(peak), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=INPUTS + tuple(EPOCHS) + ("alignment",))
    p.add_argument("--root", type=Path, default=Path("private"))
    p.add_argument("--develop", action="store_true")
    p.add_argument("--raw-centers", action="store_true")
    p.add_argument("--lr", type=float)
    run(p.parse_args())
