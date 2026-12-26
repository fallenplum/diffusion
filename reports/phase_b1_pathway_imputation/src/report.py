"""Aggregate fixed held-out predictions. No tuning or model updates.

Units are patients, not tiles or patient-pathway entries. Positive paired gains
favor the proposed method unless specified. Bootstraps condition on fitted
models. Only aggregate CSV files leave the private working directory.
"""

from pathlib import Path
from dataclasses import dataclass, fields
from collections import defaultdict
from time import perf_counter
import argparse
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from model import normalize
from splits import inputs, training, targets, splits, NUM, SEEDS
from risk import choose, PairedAllocation


FOCAL = (
    "Direct",
    "DirectSearch",
    "DirectPerTask",
    "Contrast",
    "StackRanks",
    "Matched50",
    "Stack50",
    "GlobalCov",
    "MeanSD",
    "AppearanceContrast",
    "BagContrast",
    "RankSpan",
    "Bridge_ridge",
    "Shuffle1",
)
REPEATS = {"Rotate": 10, "Shuffle": 5, "ShuffleDirect": 5, "RankShuffle": 5, "RankWithin": 5, "SiteShuffle": 5}
RUNS = ("mean", "attn", "var", "query", "top", "summary", "compact", "alignment")
ALLOCATION = (
    "Global",
    "Profile",
    "Mean",
    "NeighborSD",
    "Profile+Neighbors",
    "LinearProfile",
    "RBFProfile",
    "Visual",
    "Joint",
    "Magnitude",
    "Profile+Gain",
    "Profile+Neighbors+Gain",
    "LinearProfile+Gain",
    "RBFProfile+Gain",
    "Visual+Gain",
    "Joint+Gain",
    "Oracle",
)


@dataclass
class Cases:
    y: np.ndarray
    median: np.ndarray
    low: np.ndarray
    high: np.ndarray
    fold: np.ndarray
    site: np.ndarray

    def subset(self, index):
        return Cases(*(getattr(self, f.name)[index] for f in fields(self)))


def cases(root, meta, name):
    train, _ = training(meta, name)
    truth = targets(root, meta, name)
    y, median, lo, hi = [np.empty_like(truth) for j in range(4)]
    fold = np.zeros(NUM[name], int)
    for split in splits(meta, [name]):
        rows = split.rows
        ref = train[split.a]
        mu = ref.mean(0)
        sd = ref.std(0).clip(min=1.0e-12)
        y[rows] = (truth[rows] - mu) / sd
        lo[rows], median[rows], hi[rows] = (np.quantile(ref, [0.1, 0.5, 0.9], axis=0) - mu) / sd
        fold[rows] = split.number
    if name == "external":
        site = np.zeros(len(y), int)
    elif name == "extra":
        with np.load(root / "extension/extra45.npz") as z:
            site = z["site"]
    else:
        site = meta["site"]
    return Cases(y, median, y < lo, y > hi, fold, site)


def archive(file, prefix):
    return {k[len(prefix) :]: file[k] for k in file if k.startswith(prefix)}


def ratio(q, z):
    q, z = np.asarray(q), np.asarray(z)
    return np.divide(q, z, out=np.full(q.shape, np.nan, float), where=np.abs(z) > 1.0e-12)


def corr(x, y):
    x = x - x.mean(0)
    y = y - y.mean(0)
    return ratio((x * y).sum(0), np.sqrt((x * x).sum(0) * (y * y).sum(0)))


def boot(n, groups=None, reps=5000, seed=1209):
    """Replicate row frequencies for a paired percentile bootstrap."""
    rng = np.random.default_rng(seed)
    if groups is None:
        idx = np.arange(n)
    else:
        idx = np.unique(groups, return_inverse=True)[1]
    m = int(idx.max()) + 1
    w = rng.multinomial(m, np.repeat(1 / m, m), size=reps)[:, idx].astype(float)
    return w / w.sum(1, keepdims=True)


def interval(v):
    q = np.nanpercentile(v, [2.5, 97.5], axis=0)
    return q[0], q[1]


def corr_resamples(w, x, y):
    """Rows of w are fractional frequencies. Average only defined pathway correlations."""
    a = w @ x
    b = w @ y
    numer = w @ (x * y) - a * b
    denom = np.sqrt((w @ (x * x) - a * a).clip(min=0) * (w @ (y * y) - b * b).clip(min=0))
    r = ratio(numer, denom)
    return ratio(np.nansum(r, axis=1), np.isfinite(r).sum(1))


def summary_pcc(r):
    good = r[np.isfinite(r)]
    return np.mean(good) if len(good) else np.nan


def within(e, site):
    levels = np.unique(site)
    ss = 0.0
    for s in levels:
        part = e[site == s]
        ss += np.sum((part - part.mean(0)) ** 2)
    return ss / ((len(site) - len(levels)) * e.shape[1])


def groupavg(x, g):
    return np.mean([np.mean(x[g == k]) for k in np.unique(g)])


def basic(y, p):
    return dict(mse=np.mean((y - p) ** 2), mae=np.mean(abs(y - p)), pcc=summary_pcc(corr(y, p)))


def stats(c, p, by_site=False):
    y = c.y
    e = p - y
    pearson = corr(y, p)
    spearman = corr(rankdata(y, axis=0), rankdata(p, axis=0))
    mse = (e * e).mean(1)
    average = pearson[np.isfinite(pearson)]
    summary = dict(
        mse=mse.mean(),
        mae=np.mean(abs(e)),
        r2=1 - mse.mean() / np.mean(y * y),
        pcc=summary_pcc(pearson),
        spearman=summary_pcc(spearman),
        median_pcc=np.median(average) if len(average) else np.nan,
        positive_pcc=(average > 0).sum() if len(average) else np.nan,
        fold_pcc=summary_pcc(np.array([summary_pcc(corr(y[c.fold == j], p[c.fold == j])) for j in np.unique(c.fold)])),
        mean_sd_ratio=np.mean(p.std(0) / y.std(0)),
        bias_mse=(e.mean(0) ** 2).mean(),
        centered_residual_mse=e.var(0).mean(),
        tail_mae=np.mean(abs(e[c.low | c.high])),
        median_gain=np.mean(abs(y - c.median) - abs(e)),
    )
    if by_site:
        summary.update(within_site_mse=within(e, c.site), equal_site_mse=groupavg(mse, c.site))
    return summary, mse, pearson, spearman


def effect_rows(rows, label, key, d, weights, cluster=None, corr_gap=None):
    """Patient resampling and optional source-block resampling for a paired difference."""
    for scheme, w in [("patient", weights), ("site", cluster)]:
        if w is None:
            continue
        result = dict(**label, comparison=key, unit=scheme)
        for name, loss in d.items():
            result[name] = np.mean(loss)
            result[name + "_lo"], result[name + "_hi"] = interval(w @ loss)
        if corr_gap is not None:
            result["pcc_gain"], samples = corr_gap
            result["pcc_gain_lo"], result["pcc_gain_hi"] = interval(samples)
        rows.append(result)


def collapse(pred):
    groups = defaultdict(list)
    for k in pred:
        found = re.fullmatch(r"(ShuffleDirect|Shuffle|Rotate|RankShuffle|RankWithin|SiteShuffle)([0-9]+)", k)
        groups[found.group(1) if found else k].append(k)
    return groups


def stability(rows, label, kind, level, method, y, p, ref):
    # Only the original within-stratum comparison gets intervals. The
    # post-hoc error deciles were themselves selected on these differences.
    gain = ((p - y) ** 2 - (ref - y) ** 2).mean(1)
    limits = {}
    if method == "Direct" and kind in {"fold", "diagnosis", "size", "assay", "source_size_rank"}:
        lo, hi = interval(boot(len(y)) @ gain)
        limits = dict(direct_gain_lo=lo, direct_gain_hi=hi)
    rows.append(
        dict(
            **label,
            breakdown=kind,
            level=level,
            method=method,
            group_n=len(y),
            **basic(y, p),
            mse_gain=gain.mean(),
            **limits,
        )
    )


def subgroups(rows, label, pred, c, meta):
    n = len(c.y)
    scheme = label["split"]
    where = {}
    if scheme in ("history", "site"):
        for j in np.unique(c.fold):
            where["fold", str(j)] = c.fold == j
        where["diagnosis", "COAD"] = ~meta["rect"]
        where["diagnosis", "READ"] = meta["rect"]
        where["assay", "complete"] = ~meta["mask"]
        where["assay", "3024_missing"] = meta["mask"]
        sizes = np.bincount(c.site)
        descending = np.argsort(-sizes, kind="stable")
        where["size", "except_largest_source"] = c.site != descending[0]
        where["size", "singletons_pooled"] = sizes[c.site] == 1
        for j, s in enumerate(descending):
            if sizes[s] >= 10:
                where["source_size_rank", str(j + 1)] = c.site == s
        single_methods = [v[0] for v in collapse(pred).values() if len(v) == 1]
        for (kind, level), idx in where.items():
            for m in single_methods if kind == "fold" else FOCAL:
                if m in pred:
                    stability(rows, label, kind, level, m, c.y[idx], pred[m][idx], pred["Contrast"][idx])
    for m in ("Direct", "DirectSearch", "Matched50", "StackRanks", "Bridge_ridge"):
        d = ((pred[m] - c.y) ** 2 - (pred["Contrast"] - c.y) ** 2).mean(1)
        order = np.argsort(d, kind="stable")
        for level, idx in [
            ("most_harmed", order[: int(np.ceil(n * 0.1))]),
            ("most_helped", order[-int(np.ceil(n * 0.1)) :]),
        ]:
            stability(rows, label, "posthoc_error_decile", level, m, c.y[idx], pred[m][idx], pred["Contrast"][idx])


def profiles(out, label, c, pred, meta, w, cluster):
    ref = pred["Contrast"]
    truth = c.y
    core = (ref - truth) ** 2
    ref_mse = core.mean(1)
    ref_mae = abs(ref - truth).mean(1)
    is_source = label["split"] == "site"
    external = label["split"] == "external"
    if external:
        ref_r = corr_resamples(w, truth, ref)
    ref_pcc = summary_pcc(corr(truth, ref))
    for method, members in collapse(pred).items():
        rows = []
        losses = []
        absolute = []
        rp = []
        for key in members:
            p = pred[key]
            desc, mse, r, rho = stats(c, p, is_source)
            rows.append(desc)
            losses.append(mse)
            absolute.append(abs(p - truth).mean(1))
            if external and method not in ("Intercept", "Contrast"):
                rp.append(corr_resamples(w, truth, p))
            if len(members) > 1:
                stability(out["stability"], label, "perturbation", key, method, truth, p, ref)
            if len(members) == 1:
                lo = hi = np.full(len(r), np.nan)
                if key == "Direct":
                    lo, hi = interval(w @ ((truth - p) ** 2 - core))
                for j, name in enumerate(meta["names"]):
                    out["pathways"].append(
                        dict(
                            **label,
                            method=method,
                            pathway=name,
                            pcc=r[j],
                            spearman=rho[j],
                            mse=np.mean((p[:, j] - truth[:, j]) ** 2),
                            mae=np.mean(abs(p[:, j] - truth[:, j])),
                            r2=1 - np.mean((p[:, j] - truth[:, j]) ** 2) / np.mean(truth[:, j] ** 2),
                            sd_pred=p[:, j].std(),
                            sd_true=truth[:, j].std(),
                            bias=(p[:, j] - truth[:, j]).mean(),
                            mse_gain=np.mean((p[:, j] - truth[:, j]) ** 2 - core[:, j]),
                            direct_gain_lo=lo[j],
                            direct_gain_hi=hi[j],
                        )
                    )
        if method in REPEATS:
            expected = 1 if external and method in ("Shuffle", "ShuffleDirect") else REPEATS[method]
            assert len(members) == expected
        average = {name: np.mean([r[name] for r in rows]) for name in rows[0]}
        err = np.mean(losses, axis=0)
        diff = err - ref_mse
        out["profiles"].append(
            dict(
                **label,
                method=method,
                variants=len(members),
                **average,
                mse_gain=diff.mean(),
                win_fraction=np.mean(diff > 0) if method != "Contrast" else np.nan,
                median_gain_mse=np.median(diff),
                sd_between_variants=np.std([s["mse"] for s in rows]),
            )
        )
        if method == "Contrast":
            continue
        cg = None
        if rp:
            cg = (ref_pcc - average["pcc"], ref_r - np.mean(rp, axis=0))
        effect_rows(
            out["comparisons"],
            dict(**label, endpoint="profile", reference="Contrast"),
            method,
            dict(mse_gain=diff, mae_gain=np.mean(absolute, axis=0) - ref_mae),
            w,
            cluster,
            cg,
        )
    subgroups(out["stability"], label, pred, c, meta)


def fold_exchange(error, mask, fold, site=None):
    """Expectation of list exchange with replacement within the same test block."""
    groups = fold if site is None else np.unique(np.column_stack([fold, site]), axis=0, return_inverse=True)[1]
    swap = np.zeros(len(error))
    overlap = np.zeros(len(error))
    for g in np.unique(groups):
        q = groups == g
        freq = mask[q].mean(0)
        k = mask[q][0].sum()
        swap[q] = error[q] @ freq / k
        overlap[q] = freq @ freq / k
    return swap, overlap


def selected(c, point, mask, carry_site):
    k = mask[0].sum()
    assert np.all(mask.sum(1) == k)
    err = abs(c.y - point)
    null = abs(c.y - c.median)
    own = (err * mask).mean(1) * err.shape[1] / k
    median = (null * mask).sum(1) / k
    swap, similar = fold_exchange(err, mask, c.fold)
    site_swap = np.nan
    if carry_site:
        site_swap = (fold_exchange(err, mask, c.fold, c.site)[0] - own).mean()
    tail = c.low | c.high
    tail_rate = (mask & tail).sum(1) / k
    measures = dict(
        mae=own.mean(),
        median_mae=median.mean(),
        net_gain=(median - own).mean(),
        swap_gain=(swap - own).mean(),
        site_swap_gain=site_swap,
        expected_overlap=similar.mean(),
        magnitude=abs(point - c.median)[mask].mean(),
        tail_share=tail_rate.mean(),
        tail_recall=ratio((mask & tail).sum(), tail.sum()).item(),
        low_recall=ratio((mask & c.low).sum(), c.low.sum()).item(),
        high_recall=ratio((mask & c.high).sum(), c.high.sum()).item(),
        tail_mae=np.mean(err[tail & mask]) if np.any(tail & mask) else np.nan,
        beats_median=np.mean(err[mask] < null[mask]),
    )
    return measures, {"mae": own, "net": median - own, "tail": tail_rate}


def interactions(matrix, group):
    """Remove additive patient and group-by-pathway terms for evaluation only."""
    q = matrix - matrix.mean(1, keepdims=True)
    for g in np.unique(group):
        rows = group == g
        q[rows] -= q[rows].mean(0)
    return q


def selection_audit(out, label, c, point, costs, names, w, cluster):
    """Secondary analysis on fixed scores, no new risk model."""
    errors = abs(c.y - point)
    groups = {"fold": c.fold}
    if label["split"] != "external":
        groups["source"] = np.unique(np.c_[c.fold, c.site], axis=0, return_inverse=True)[1]
    losses = {k: {} for k in groups}
    absolute = (
        "Global",
        "Mean",
        "Profile",
        "Profile+Neighbors",
        "LinearProfile",
        "AbsoluteProfile",
        "RBFProfile",
        "Visual",
        "Joint",
        "Oracle",
    )
    for method in (*absolute, "NeighborSD", "Magnitude", "Joint+Gain", "LinearProfile+Gain"):
        risk = costs[method]
        kept = choose(risk, 25)
        matrix = {}
        for k, g in groups.items():
            e = interactions(errors, g)
            r = np.zeros_like(e) if method == "Global" else interactions(risk, g)
            matrix[k] = e, r
            if method in absolute:
                losses[k][method] = ((r - e) ** 2).mean(1)
        ids = [("pooled", np.ones(len(point), bool))]
        if len(np.unique(c.fold)) > 1:
            ids.extend((str(f), c.fold == f) for f in np.unique(c.fold))
        for key, i in ids:
            audit = {}
            for k, (e, r) in matrix.items():
                audit[k + "_corr"] = float(ratio((e[i] * r[i]).sum(), np.linalg.norm(e[i]) * np.linalg.norm(r[i])))
                if method in absolute:
                    audit[k + "_loss"] = losses[k][method][i].mean()
                    audit[k + "_r2"] = 1 - float(ratio(audit[k + "_loss"], np.mean(e[i] ** 2)))
            m = kept[i]
            out["selection"].append(
                dict(
                    **label,
                    fold=key,
                    fold_n=int(i.sum()),
                    method=method,
                    selected_mae=errors[i][m].mean(),
                    net_gain=(abs(c.y[i] - c.median[i])[m] - errors[i][m]).mean(),
                    **audit,
                    **dict(zip(names, m.sum(0))),
                )
            )
    for k, items in losses.items():
        for ref in ("Profile+Neighbors", "Joint"):
            for name, loss in items.items():
                if name != ref:
                    effect_rows(
                        out["comparisons"],
                        dict(**label, endpoint="risk_interaction_" + k, reference=ref),
                        name,
                        dict(mse_gain=loss - items[ref]),
                        w,
                        cluster,
                    )


def risks(out, label, c, point, costs, w, cluster, names):
    err = abs(c.y - point)
    costs = dict(costs, Oracle=err)
    selection_audit(out, label, c, point, costs, names, w, cluster)
    extra = label["split"] == "external"

    def record(k, kind, masks):
        summary = {}
        for name, mask in masks.items():
            desc, summary[name] = selected(c, point, mask, not extra)
            out["risk"].append(dict(**label, method=name, k=k, allocation=kind, **desc))
        if k == 25:
            for reference in ("Joint", "Joint+Gain", "Profile+Neighbors"):
                r = summary[reference]
                for name, e in summary.items():
                    if reference == name or (
                        reference == "Profile+Neighbors"
                        and name not in ("Global", "Mean", "Profile", "LinearProfile", "NeighborSD", "Oracle")
                    ):
                        continue
                    effect_rows(
                        out["comparisons"],
                        dict(**label, endpoint=kind, reference=reference),
                        name,
                        dict(
                            mae_gain=e["mae"] - r["mae"],
                            net_advantage=r["net"] - e["net"],
                            tail_share_advantage=r["tail"] - e["tail"],
                        ),
                        w,
                        cluster,
                    )

    for k in range(5, 51, 5):
        record(k, "free", {name: choose(v, k) for name, v in costs.items()})
    for balanced, kind in [(False, "pairs"), (True, "pairs+quota")]:
        masks = {key: np.zeros_like(err, dtype=bool) for key in ALLOCATION}
        for j in np.unique(c.fold):
            idx = c.fold == j
            problem = PairedAllocation(abs(point[idx] - c.median[idx]), seed=37)
            for key in ALLOCATION:
                masks[key][idx] = problem.choose(-costs[key][idx], balanced=balanced)
        record(25, kind, masks)


def decompose(out, label, c, baseline, pred, model, control, pct=100, seed=None):
    """Post-hoc identity. No new parameter is estimated from any outcome here."""
    residual = c.y - baseline
    delta = pred - baseline
    align = 2 * delta * residual
    energy = delta * delta
    gain = align - energy
    base_bias = (residual.mean(0) ** 2).mean()
    new_bias = ((residual - delta).mean(0) ** 2).mean()
    shift = base_bias - new_bias
    # Least-squares projection of the *prediction differences* onto each
    # original prediction axis. The axes do not use any RNA outcomes.
    u = baseline - baseline.mean(0)
    a = (delta * u).sum(0) / (u * u).sum(0).clip(min=1.0e-12)
    scaling = u * a
    other = delta - delta.mean(0) - scaling
    scale_gain = np.mean(2 * residual * scaling - scaling**2)
    orthogonal_gain = np.mean(2 * residual * other - other**2)
    np.testing.assert_allclose(shift + scale_gain + orthogonal_gain, gain.mean(), atol=1.0e-10)
    tail = c.low | c.high
    group_gain = np.nan
    if label["split"] == "site":
        group_gain = 0.0
        for s in np.unique(c.site):
            ix = c.site == s
            e = residual[ix].mean(0)
            t = delta[ix].mean(0)
            group_gain += ix.mean() * np.mean(2 * e * t - t * t)
    np.testing.assert_allclose(gain.mean(), np.mean(residual**2 - (c.y - pred) ** 2), atol=1.0e-10)
    out["mechanism"].append(
        dict(
            **label,
            control=control,
            model=model,
            train_percent=pct,
            seed=seed,
            twice_alignment=align.mean(),
            energy=energy.mean(),
            mse_gain=gain.mean(),
            pathway_mean_gain=shift,
            scale_gain=scale_gain,
            orthogonal_gain=orthogonal_gain,
            patient_centered_gain=gain.mean() - shift,
            site_mean_gain=group_gain,
            within_site_gain=gain.mean() - group_gain,
            tail_contribution=(gain * tail).mean(),
            middle_contribution=(gain * ~tail).mean(),
            tail_change=gain[tail].mean(),
            middle_change=gain[~tail].mean(),
            positive_pathways=int((gain.mean(0) > 0).sum()),
            positive_patients=int((gain.mean(1) > 0).sum()),
        )
    )


def inspect_predictions(out, label, c, pred):
    for key in (
        "Direct",
        "DirectSearch",
        "Stack50",
        "Matched50",
        "StackRanks",
        "BagContrast",
        "GlobalCov",
        "AppearanceContrast",
        "RankSpan",
        "RankBlock",
        "RankIsotropic",
        "Bridge_ridge",
    ):
        decompose(out, label, c, pred[key], pred["Contrast"], "Contrast", key)
    for key in ("Stack50", "Matched50", "StackRanks", "BagContrast", "Bridge_ridge"):
        decompose(out, label, c, pred["Direct"], pred[key], key, "Direct")


def sample_sizes(out, label, c, pred, rows):
    for pct in (25, 50):
        for s in SEEDS:
            decompose(
                out, label, c, rows[f"Direct_{pct}_{s}"], rows[f"Contrast_{pct}_{s}"], "Contrast", "Direct", pct, s
            )
    for method in ("Direct", "Stack50", "StackRanks", "Contrast"):
        for pct in (25, 50, 100):
            estimates = [pred[method]] if pct == 100 else [rows[f"{method}_{pct}_{s}"] for s in SEEDS]
            values = [basic(c.y, x) for x in estimates]
            avg = {key: np.mean([a[key] for a in values]) for key in values[0]}
            out["stability"].append(
                dict(
                    **label,
                    method=method,
                    breakdown="training_percent",
                    level=pct,
                    group_n=len(c.y),
                    **avg,
                    sd_between_variants=np.std([a["mse"] for a in values]),
                )
            )


def neural(root, scheme):
    active = RUNS if scheme != "external" else ("alignment",)
    for run in active:
        with np.load(root / "runs" / (run + ".npz")) as z:
            assert tuple(z["seeds"]) == SEEDS
            yield from archive(z, scheme + "__").items()


def run_scheme(root, meta, z, encoder, scheme, subset, out, core_only):
    name = "history" if scheme == "fold5" else scheme
    c = cases(root, meta, name).subset(subset)
    label = dict(encoder=encoder, split=scheme, n=len(c.y))
    pred = {k: p[subset] for k, p in archive(z, "pred__" + name + "__").items()}
    cost = {k: p[subset] for k, p in archive(z, "cost__" + name + "__").items()}
    if not core_only and encoder == "uni":
        for key, array in neural(root, name):
            for seed, raw in zip(SEEDS, array):
                stability(out["stability"], label, "seed", str(seed), key, c.y, raw[subset], pred["Contrast"])
            pred[key] = np.mean(array[:, subset].astype(float), axis=0)
    w = boot(len(c.y))
    wc = boot(len(c.y), c.site) if scheme == "site" else None
    profiles(out, label, c, pred, meta, w, wc)
    inspect_predictions(out, label, c, pred)
    risks(out, label, c, pred["Contrast"], cost, w, wc, meta["names"])
    if encoder == "uni" and scheme in ("history", "site"):
        sample_sizes(out, label, c, pred, archive(z, "curves__" + name + "__"))


def spectrum(g):
    """Numerical and participation ranks, in the centered patient space."""
    val = np.linalg.eigvalsh(g)
    pos = val[val > 1e-10 * val.max()]
    return len(pos), pos.sum() ** 2 / (pos @ pos), pos[0] / pos[-1]


def timing(root, out, core_only):
    meta = inputs(root, external=True)
    stats = {}
    for sp in splits(meta, ("history", "site", "extra", "external")):
        r = training(meta, sp.name)[1]
        rank, participation, ratio_min = spectrum(normalize(r[np.ix_(sp.a, sp.a)]))
        stats[sp.name, sp.number] = dict(
            n_train=len(sp.a),
            rna_rank=rank,
            rna_participation_rank=participation,
            rna_min_to_max=ratio_min,
        )
    for enc in ("uni", "conch"):
        with np.load(root / (enc + "_predictions.npz")) as z:
            conf = archive(z, "config__")
            for j in range(len(conf["fold"])):
                row = {k: v[j] for k, v in conf.items()}
                out["cost"].append(dict(encoder=enc, stage="analytic", **row, **stats[row["scheme"], row["fold"]]))
    if not core_only:
        for run in RUNS:
            with np.load(root / "runs" / (run + ".npz")) as z:
                for s, sec in archive(z, "time_").items():
                    out["cost"].append(dict(encoder="uni", stage=run, scheme=s, model_s=float(sec)))
                out["cost"].append(
                    dict(
                        encoder="uni",
                        stage=run,
                        scheme="total_with_loading",
                        model_s=float(z["seconds"]),
                        peak_allocated_MiB=float(z["peak"]),
                    )
                )


def check():
    """Compare probability-weighted correlations with explicit resampling."""
    rng = np.random.default_rng(45)
    y, p = rng.normal(size=(2, 27, 5))
    for g in (None, np.arange(len(y)) % 6):
        w = boot(len(y), g, reps=32)
        np.testing.assert_allclose(w.sum(1), np.ones(len(w)))
        direct = []
        for row in w:
            count = np.rint(row / row[row > 0].min()).astype(int)
            idx = np.repeat(np.arange(len(y)), count)
            if np.allclose(count / count.sum(), row):
                direct.append(summary_pcc(corr(y[idx], p[idx])))
            else:
                direct.append(np.nan)
        keep = np.isfinite(direct)
        assert np.any(keep)
        np.testing.assert_allclose(np.asarray(direct)[keep], corr_resamples(w, y, p)[keep], atol=1e-9)
    site = np.repeat(np.arange(3), [3, 10, 14])
    e = y - p
    cost = 0.0
    for k in np.unique(site):
        err = e[site == k]
        ii, jj = np.triu_indices(len(err), 1)
        cost += (len(err) - 1) * np.mean((err[ii] - err[jj]) ** 2) / 2
    np.testing.assert_allclose(within(e, site), cost / (len(y) - 3))
    s = np.arange(len(y)) % 6
    off = rng.normal(size=(len(y), 1)) + rng.normal(size=(6, 5))[s]
    np.testing.assert_allclose(interactions(y + off, s), interactions(y, s), atol=1e-12)
    print("Weighted correlations, within-source differences and removal of additive terms agree.")


def panel_summary(root, meta):
    """Label concordance within TCGA and descriptive shift. Never used for fitting."""
    full = meta["y"]
    restricted = meta["shared"]
    transferred = targets(root, meta, "external")
    frame = pd.read_csv(root / "gene_coverage.csv").set_index("pathway").loc[meta["names"]].reset_index()
    frame["tcga_panel_pearson"] = corr(full, restricted)
    frame["tcga_panel_spearman"] = corr(rankdata(full, axis=0), rankdata(restricted, axis=0))
    ref = restricted.mean(0)
    scale = restricted.std(0)
    frame["mean_tcga_full"] = full.mean(0)
    frame["sd_tcga_full"] = full.std(0)
    frame["mean_tcga_shared"] = ref
    frame["sd_tcga_shared"] = scale
    frame["mean_cptac"] = transferred.mean(0)
    frame["sd_cptac"] = transferred.std(0)
    frame["cptac_shift_z"] = (transferred.mean(0) - ref) / scale
    frame["cptac_sd_ratio"] = transferred.std(0) / scale
    lo, hi = np.quantile(restricted, [0.1, 0.9], axis=0)
    frame["fraction_cptac_outside_tcga_deciles"] = ((transferred < lo) | (transferred > hi)).mean(0)
    return frame.to_dict("records")


def run(args):
    start = perf_counter()
    root = args.root
    out = defaultdict(list)
    meta = inputs(root, external=True)
    for encoder in ("uni", "conch"):
        with np.load(root / (encoder + "_predictions.npz")) as z:
            for name in ["history", "fold5", "site"] + (["extra", "external"] if encoder == "uni" else []):
                subset = meta["fold"] == 5 if name == "fold5" else slice(None)
                run_scheme(root, meta, z, encoder, name, subset, out, args.core_only)
                print(encoder, name, "elapsed_s", round(perf_counter() - start, 2), flush=True)
    timing(root, out, args.core_only)
    if (root / "gene_coverage.csv").exists():
        out["gene_coverage"] = panel_summary(root, meta)
    dest = args.out
    dest.mkdir(exist_ok=True, parents=True)
    for key, rows in out.items():
        table = pd.DataFrame(rows)
        table.to_csv(dest / (key + ".csv"), index=False, float_format="%.10g")
        print(key, len(table))
    trial = pd.DataFrame(out["profiles"])
    print(
        trial[trial.method.isin(["Direct", "Contrast", "Stack50", "StackRanks"])][
            ["encoder", "split", "method", "mse", "mae", "pcc", "r2"]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("private"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--core-only", action="store_true", help="Provisional summary while neural runs are in progress")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        check()
    else:
        run(args)
