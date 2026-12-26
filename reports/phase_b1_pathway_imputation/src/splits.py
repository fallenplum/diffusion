"""Fixed splits, training-only input views, and outcome access for scoring."""

from dataclasses import dataclass
import numpy as np
from model import normalize, combine, site_folds, train_targets

NUM = {"history": 512, "site": 512, "extra": 45, "external": 106}
START = {"history": 0, "site": 0, "extra": 512, "external": 557}
SEEDS = (37, 73, 109)
ENCODERS = ("uni", "conch")


@dataclass
class Split:
    name: str
    number: int
    a: np.ndarray
    b: np.ndarray

    @property
    def rows(self):
        return self.b - START[self.name]


def splits(meta, schemes):
    ids = np.arange(512)
    for name in schemes:
        if name in ("extra", "external"):
            yield Split(name, 0, ids, np.arange(NUM[name]) + START[name])
        else:
            if name == "history":
                fold = meta["fold"]
            elif name == "site":
                fold = site_folds(meta["site"])
            elif name == "development":
                fold = meta["fold"][meta["fold"] != 5]
                sub = ids[meta["fold"] != 5]
                for j in np.unique(fold):
                    yield Split("history", int(j), sub[fold != j], sub[fold == j])
                continue
            else:
                raise ValueError(name)
            for j in np.unique(fold):
                yield Split(name, int(j), ids[fold != j], ids[fold == j])


def inputs(root, external=False):
    with np.load(root / "meta.npz") as h:
        meta = dict(h)
    if external:
        with np.load(root / "coad/targets.npz") as h:
            assert np.array_equal(meta["names"], h["names"])
            meta["shared"] = h["source"]
    with np.load(root / "coad/rna_kernel.npz") as h:
        meta["rna"] = h["original"]
        if external:
            meta["rna_shared"] = h["shared"]
    return meta


def training(meta, name):
    if name == "external":
        return meta["shared"], meta["rna_shared"]
    return meta["y"], meta["rna"]


def targets(root, meta, name):
    """For evaluation only. Target RNA is unavailable to any prediction routine."""
    if name in ("history", "site"):
        return meta["y"]
    file = "coad/targets.npz" if name == "external" else "extension/extra45.npz"
    with np.load(root / file) as h:
        return h["y"]


class Library:
    """Use only training references for transformations of an unseen image."""

    def __init__(self, root, encoder, external=False, include_mmd=False, only=None):
        self.banks = {}
        with np.load(root / (encoder + "_kernels.npz")) as z:
            for k in z.files if only is None else only:
                self.banks[k] = z[k].astype(float)
        if include_mmd:
            with np.load(root / "mmd.npz") as z:
                self.banks.update(dict(z))
        self.query = {}
        if external:
            with np.load(root / "coad/cross.npz") as z:
                self.query = dict(z)

    def keys(self, name):
        return self.banks.keys() if name != "external" else set(self.query) & set(self.banks)

    def raw(self, key, a, b):
        k = self.banks[key]
        if np.max(b) >= START["external"]:
            rows = b - START["external"]
            cross = self.query[key][np.ix_(rows, a)]
            diag = self.query[key + "_diag"][rows]
        else:
            cross = k[np.ix_(b, a)]
            diag = k.diagonal()[b]
        return k[np.ix_(a, a)], cross, diag

    def view(self, key, a, b):
        g, t, _ = self.raw(key, a, b)
        return normalize(g, t)

    def mix(self, a, b, keys=("bag", "adj")):
        return combine(*(self.view(k, a, b) for k in keys))


def split_targets(meta, split):
    y, r = training(meta, split.name)
    a = split.a
    t, mu, sd = train_targets(y[a])
    gram = normalize(r[np.ix_(a, a)])
    return t, mu, sd, gram


def score(z, t):
    x = z - z.mean(0)
    y = t - t.mean(0)
    corr = (x * y).sum(0) / np.sqrt((x * x).sum(0) * (y * y).sum(0)).clip(min=1.0e-12)
    return np.array([np.mean((z - t) ** 2), np.mean(abs(z - t)), corr.mean()])
