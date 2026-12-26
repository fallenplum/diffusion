"""Rebuild the study figures from anonymous aggregate tables.

Run python paper/figures.py from the project root. With --svg also export
editable SVGs. The --preview option adds PNG proofs for local inspection.
"""

from pathlib import Path
import argparse

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "results"
INK = "#162B3A"
NEUTRAL = "#4D6071"
PALE = "#E6EEF3"
RULE = "#CFDBE2"
TEAL = "#006D68"
ICE = "#E2F2EF"
BLUE = "#275C98"
RUST = "#AD4925"
VIOLET = "#72569E"
GOLD = "#AC6C00"
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8,
        "text.color": INK,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.labelcolor": INK,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": NEUTRAL,
        "axes.linewidth": 0.65,
        "axes.labelsize": 8,
        "legend.frameon": False,
        "xtick.color": NEUTRAL,
        "ytick.color": NEUTRAL,
        "xtick.labelsize": 7.7,
        "ytick.labelsize": 7.7,
        "xtick.major.size": 2.7,
        "ytick.major.size": 2.7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "savefig.facecolor": "white",
    }
)


def canvas(w, h):
    fig = plt.figure(figsize=(w / 72, h / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    ax.set_axis_off()
    return fig, ax


def label(ax, x, y, s, fs=8.4, color=INK, bold=False, align="center", **kw):
    return ax.text(x, y, s, ha=align, va="center", fontsize=fs, color=color, weight="bold" if bold else "normal", **kw)


def panel(ax, x, y, ltr, heading, fs=9.6):
    label(ax, x, y - 0.4, ltr, 11.5, INK, True, "left")
    label(ax, x + 14, y, heading, fs, INK, True, "left")


def segment(ax, points, col=RULE, lw=0.7, z=1):
    a, b = zip(*points)
    return ax.plot(a, b, color=col, lw=lw, solid_capstyle="butt", zorder=z)


def block(ax, x, y, w, h, fc="white", ec="none", lw=0.6):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=lw))


def arrow(ax, xy, uv, col=NEUTRAL):
    ax.add_patch(FancyArrowPatch(xy, uv, shrinkA=0, shrinkB=0, arrowstyle="-|>", mutation_scale=7, color=col, lw=0.8))


def pipeline():
    # The lattice and permission masks are diagrams, not patient data.
    fig, ax = canvas(516, 138)
    for x, end, tag, caption in [
        (1, 145, "a", "Slide features"),
        (160, 373, "b", "Training with paired RNA"),
        (389, 515, "c", "Inference"),
    ]:
        panel(ax, x, 8, tag, caption)
        segment(ax, [(x, 18), (end, 18)], RULE, 0.9)
    for x in (152, 381):
        segment(ax, [(x, 3), (x, 136)], RULE)
    rows = ["  abba ", " acbcba", "acdddaa", "badcbac", "aadbaac", " ababca", "  acaa "]
    palette = {"a": "#CFDBE6", "b": "#AABDD3", "c": "#809FBF", "d": "#5A84AE"}
    for i, row in enumerate(rows):
        for j, t in enumerate(row):
            if t != " ":
                block(ax, 2 + 7.35 * j, 28 + 7.35 * i, 6.7, 6.7, palette[t])
    ox, oy = 2 + 7.35 * 3 + 3.35, 28 + 7.35 * 3 + 3.35
    for i, j in ((0, -1), (1, 0), (0, 1), (-1, 0)):
        segment(ax, [(ox, oy), (ox + 7.35 * i, oy + 7.35 * j)], INK, 1)
    ax.scatter([ox], [oy], s=16, c=INK, zorder=3)
    label(ax, 27.5, 87, "Tile grid", 8, NEUTRAL)
    segment(ax, [(56, 53), (64, 53)], NEUTRAL, 0.8)
    segment(ax, [(64, 36), (64, 71)], NEUTRAL, 0.8)
    for pos, txt, math in [(36, "All tiles", r"$X$"), (71, "Local change", r"$L M X$")]:
        arrow(ax, (64, pos), (74, pos))
        label(ax, 111, pos - 5, txt, 8.4, BLUE, True)
        label(ax, 111, pos + 7, math, 9.2)
    arrow(ax, (111, 84), (111, 98))
    block(ax, 1, 101, 144, 34, PALE)
    label(ax, 73, 112, "Square-root scatter", 8.7, INK, True)
    label(ax, 73, 124, "Average over slides", 8.1)
    # Rows are training queries. White cells mark excluded donors.
    groups = np.repeat([0, 1, 2], [3, 2, 3])
    for x, whole, txt in [(165, False, "Patient"), (220, True, "Source")]:
        step = 5.45
        for i in range(8):
            for j in range(8):
                absent = groups[i] == groups[j] if whole else i == j
                block(
                    ax,
                    x + step * j,
                    29 + step * i,
                    step - 0.45,
                    step - 0.45,
                    "white" if absent else BLUE,
                    RULE if absent else "none",
                    0.36,
                )
        label(ax, x + 21.6, 81.2, txt, 8.1, INK, True)
    label(ax, 214, 92.2, "White cells omit donors", 7.8, NEUTRAL)
    arrow(ax, (268, 51), (281, 51))
    for y, txt, math, col in [(33, "Prediction error", r"$Y-A_hY$", BLUE), (70, "Rank contrast", r"$B_h Z$", TEAL)]:
        label(ax, 328, y, txt, 8.4, col, True)
        label(ax, 328, y + 14, math, 9.3)
    arrow(ax, (328, 91), (328, 99))
    block(ax, 160, 101, 213, 34, ICE)
    label(ax, 266.5, 112, "Fit a shared correction under both deletions", 8.45, TEAL, True)
    label(ax, 266.5, 124, "Fold the corrected targets into the image weights", 8.05)
    for y, txt in ((36, "New slide features"), (73, "Fixed affine map"), (110, "50 pathway scores")):
        fill = TEAL if y == 110 else (ICE if y == 73 else PALE)
        block(ax, 390, y - 10, 124, 20, fill)
        label(ax, 452, y, txt, 8.7, "white" if y == 110 else INK, True)
    arrow(ax, (452, 47.7), (452, 61.5))
    arrow(ax, (452, 84.7), (452, 98.5))
    label(ax, 452, 131, "No RNA or source ID", 8.2, NEUTRAL)
    return fig


def area(fig, x, y, w, h):
    W, H = fig.get_size_inches() * 72
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def grid(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=PALE, lw=0.6)
    ax.axhline(0, color=NEUTRAL, ls=(0, (2, 2)), lw=0.65, zorder=2)


def effects():
    comps = pd.read_csv(DATA / "comparisons.csv").query("endpoint=='profile' & comparison=='Direct'")
    paths = pd.read_csv(DATA / "pathways.csv").query("encoder=='uni' & split=='site'").set_index("pathway")
    study = pd.read_csv(DATA / "stability.csv").query("encoder=='uni' & breakdown=='training_percent'")
    fig, root = canvas(516, 152)
    panel(root, 1, 8, "a", "Paired error reduction")
    panel(root, 204, 8, "b", "Held-out sources")
    panel(root, 370, 8, "c", "Training set size")
    a = area(fig, 72, 24, 119, 97)
    a.set(xlim=(-0.005, 0.035), ylim=(0, 7))
    a.set_xticks([0, 0.01, 0.02, 0.03], ["0", ".01", ".02", ".03"])
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.axvline(0, color=NEUTRAL, ls=(0, (2, 2)), lw=0.8)
    a.set_axisbelow(True)
    a.grid(axis="x", color=PALE, lw=0.6)
    rows = [
        ("uni", "history", "Historical", 6.45),
        ("uni", "site", "By source", 5.45),
        ("uni", "fold5", "Fold 5", 4.40),
        ("uni", "extra", "Additional", 3.35),
        ("conch", "history", "Historical", 1.67),
        ("conch", "site", "By source", 0.62),
    ]
    for enc, split, name, y in rows:
        unit = "site" if split == "site" else "patient"
        row = comps.query("encoder==@enc & split==@split & unit==@unit").iloc[0]
        color = TEAL if enc == "uni" else VIOLET
        a.text(-0.084, y, name, ha="right", va="center", transform=a.get_yaxis_transform(), fontsize=8.1, color=INK)
        a.plot([row.mse_gain_lo, row.mse_gain_hi], [y, y], color=color, lw=1.25, solid_capstyle="round")
        a.scatter(
            row.mse_gain,
            y,
            marker="o" if unit == "patient" else "s",
            s=23,
            c=color,
            lw=0.65,
            edgecolors="white",
            zorder=4,
        )
    label(root, 6.8, 50.8, "UNI2-h", 7.6, TEAL, True, rotation=90)
    label(root, 6.8, 105.6, "CONCH", 7.6, VIOLET, True, rotation=90)
    segment(root, [(16, 87.3), (192, 87.3)])
    a.set_xlabel("Direct MSE − corrected MSE", labelpad=3)
    b = area(fig, 236, 24, 119, 97)
    direct = paths[paths.method == "Direct"]
    fitted = paths[paths.method == "Contrast"].loc[direct.index]
    x = fitted.sd_pred - direct.sd_pred
    y = direct.mse - fitted.mse
    b.set(xlim=(-0.105, 0.14), ylim=(-0.014, 0.147))
    b.set_xticks([-0.1, 0, 0.1], ["−.10", "0", "+.10"])
    b.set_yticks([0, 0.04, 0.08, 0.12], ["0", ".04", ".08", ".12"])
    grid(b)
    b.axvline(0, color=NEUTRAL, ls=(0, (2, 2)), lw=0.65, zorder=2)
    b.scatter(x, y, color=BLUE, s=15, edgecolor="white", lw=0.45, zorder=3)
    dx = dict(
        HALLMARK_PROTEIN_SECRETION=("Protein secretion", -0.038, 0.134),
        HALLMARK_ANDROGEN_RESPONSE=("Androgen response", -0.038, 0.107),
        HALLMARK_INTERFERON_GAMMA_RESPONSE=("IFN-γ response", 0.016, 0.076),
    )
    for name, (short, t, z) in dx.items():
        b.scatter(x[name], y[name], s=27, marker="D", color=RUST, edgecolor="white", lw=0.55, zorder=4)
        b.annotate(
            short,
            (x[name], y[name]),
            xytext=(t, z),
            va="center",
            fontsize=7.5,
            ha="center" if short.startswith("IFN") else "left",
            color=INK,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.25},
            arrowprops=dict(arrowstyle="-", color=NEUTRAL, lw=0.65, shrinkB=3.2),
        )
    b.set_xlabel("Change in prediction SD", labelpad=3)
    b.set_ylabel("MSE reduction", labelpad=2)
    c = area(fig, 404, 24, 103, 97)
    c.set(xlim=(19, 106), ylim=(-0.015, 0.031))
    grid(c)
    for name, marker, col, legend in [("site", "s", TEAL, "By source"), ("history", "o", BLUE, "Historical")]:
        d = study[study.split == name].pivot(index="level", columns="method", values="mse")
        d.index = d.index.astype(int)
        d = d.sort_index()
        c.plot(
            d.index,
            d.Direct - d.Contrast,
            marker=marker,
            lw=1.45,
            color=col,
            mew=0.6,
            mec="white",
            markersize=5.1,
            label=legend,
        )
    c.set_xticks([25, 50, 100])
    c.set_yticks([-0.01, 0, 0.01, 0.02, 0.03], ["−.01", "0", ".01", ".02", ".03"])
    c.set_xlabel("Training patients used (%)", labelpad=3)
    c.set_ylabel("MSE reduction", labelpad=2)
    c.legend(
        loc="upper left",
        bbox_to_anchor=(-0.03, 1.028),
        handlelength=1.35,
        handletextpad=0.4,
        fontsize=7.7,
        borderaxespad=0.4,
        labelspacing=0.28,
    )
    return fig


def selection():
    risk = pd.read_csv(DATA / "risk.csv").query("encoder=='uni' & allocation=='free'")
    fig, root = canvas(516, 258)
    settings = [
        ("Global", NEUTRAL, "s", (0, (3, 1.4))),
        ("Profile", BLUE, "o", "solid"),
        ("Profile+Neighbors", RUST, "^", "solid"),
        ("Joint+Gain", TEAL, "D", "solid"),
    ]
    pos = [39, 208, 377]
    for j, (split, tag, title) in enumerate(
        [("history", "a", "TCGA historical"), ("site", "b", "TCGA by source"), ("external", "c", "CPTAC")]
    ):
        x = pos[j]
        panel(root, x - 23, 9, tag, title, 9.5)
        for row, name in enumerate(("mae", "net_gain")):
            ax = area(fig, x, 24 + 98 * row, 131, 81)
            for model, col, marker, style in settings:
                d = risk[(risk.split == split) & (risk.method == model)].sort_values("k")
                ax.plot(
                    d.k,
                    d[name],
                    color=col,
                    marker=marker,
                    markersize=4.1,
                    lw=1.18,
                    ls=style,
                    mew=0.45,
                    mec="white",
                    label=model,
                )
            ax.set_axisbelow(True)
            ax.grid(axis="y", lw=0.7, color=PALE)
            ax.set_xlim(3.5, 51.5)
            rng = [(0.53, 0.73), (0.53, 0.73), (0.61, 1.32)] if not row else [(0, 0.26), (0, 0.26), (-0.06, 0.27)]
            lo, hi = rng[j]
            z = risk[(risk.split == split) & (risk.method.isin([s[0] for s in settings]))][name]
            lo = min(lo, z.min() - 0.012)
            hi = max(hi, z.max() + 0.012)
            ax.set_ylim(lo, hi)
            ax.set_xticks([5, 15, 25, 35, 45, 50])
            ax.tick_params(pad=2)
            ax.axvline(25, lw=0.55, ls=(0, (2, 2)), color=NEUTRAL)
            if row and lo < 0:
                ax.axhline(0, color=NEUTRAL, lw=0.6)
            if not row:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("Pathways retained per patient", labelpad=3)
            if j == 0:
                ax.set_ylabel(["Selected MAE", "Gain over median"][row], labelpad=4)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.004),
        fontsize=8.5,
        columnspacing=2.6,
        handlelength=2.3,
        handletextpad=0.6,
    )
    return fig


def pathways():
    """Show all signatures in the scoring file's order, including losses."""
    t = pd.read_csv(DATA / "pathways.csv")
    t = t[t.encoder.eq("uni")]
    idx = t.loc[t.split.eq("history") & t.method.eq("Direct"), "pathway"]
    t = t.set_index(["split", "method", "pathway"]).sort_index()
    names = [
        "TNFα signaling via NF-κB",
        "Hypoxia",
        "Cholesterol homeostasis",
        "Mitotic spindle",
        "Wnt/β-catenin signaling",
        "TGF-β signaling",
        "IL-6/JAK/STAT3 signaling",
        "DNA repair",
        "G2/M checkpoint",
        "Apoptosis",
        "Notch signaling",
        "Adipogenesis",
        "Estrogen response, early",
        "Estrogen response, late",
        "Androgen response",
        "Myogenesis",
        "Protein secretion",
        "Interferon α response",
        "Interferon γ response",
        "Apical junction",
        "Apical surface",
        "Hedgehog signaling",
        "Complement",
        "Unfolded protein response",
        "PI3K/AKT/mTOR signaling",
        "mTORC1 signaling",
        "E2F targets",
        "MYC targets v1",
        "MYC targets v2",
        "Epithelial–mesenchymal transition",
        "Inflammatory response",
        "Xenobiotic metabolism",
        "Fatty acid metabolism",
        "Oxidative phosphorylation",
        "Glycolysis",
        "Reactive oxygen species pathway",
        "p53 pathway",
        "UV response, up",
        "UV response, down",
        "Angiogenesis",
        "Heme metabolism",
        "Coagulation",
        "IL-2/STAT5 signaling",
        "Bile acid metabolism",
        "Peroxisome",
        "Allograft rejection",
        "Spermatogenesis",
        "KRAS signaling, up",
        "KRAS signaling, down",
        "Pancreas β cells",
    ]
    expected = [
        "TNFA",
        "HYPOXIA",
        "CHOLESTEROL",
        "MITOTIC",
        "WNT",
        "TGF",
        "IL6",
        "DNA",
        "G2M",
        "APOPTOSIS",
        "NOTCH",
        "ADIPOGENESIS",
        "ESTROGEN_RESPONSE_EARLY",
        "ESTROGEN_RESPONSE_LATE",
        "ANDROGEN",
        "MYOGENESIS",
        "PROTEIN",
        "INTERFERON_ALPHA",
        "INTERFERON_GAMMA",
        "APICAL_JUNCTION",
        "APICAL_SURFACE",
        "HEDGEHOG",
        "COMPLEMENT",
        "UNFOLDED",
        "PI3K",
        "MTORC1",
        "E2F",
        "MYC_TARGETS_V1",
        "MYC_TARGETS_V2",
        "EPITHELIAL",
        "INFLAMMATORY",
        "XENOBIOTIC",
        "FATTY",
        "OXIDATIVE",
        "GLYCOLYSIS",
        "REACTIVE",
        "P53",
        "UV_RESPONSE_UP",
        "UV_RESPONSE_DN",
        "ANGIOGENESIS",
        "HEME",
        "COAGULATION",
        "IL2",
        "BILE",
        "PEROXISOME",
        "ALLOGRAFT",
        "SPERMATOGENESIS",
        "KRAS_SIGNALING_UP",
        "KRAS_SIGNALING_DN",
        "PANCREAS",
    ]
    if len(idx) != len(names) or any(not x.startswith("HALLMARK_" + s) for x, s in zip(idx, expected)):
        raise ValueError("Use the original scoring order to reproduce the labels")
    fig, ax = canvas(516, 583)
    top, dy = 44, 10.7
    bottom = top + len(idx) * dy
    for j, txt in enumerate(names):
        yy = top + j * dy
        if j % 2 == 0:
            block(ax, 0, yy, 516, dy, "#F0F5F8")
        label(ax, 2, yy + dy / 2, txt, 7.95, INK, False, "left")
    label(ax, 2, 9, "Hallmark pathway", 9.7, INK, True, "left")
    label(ax, 2, 24, "All 50 outputs", 8.3, NEUTRAL, False, "left")
    label(ax, 2, 35, "UNI2-h", 8.3, NEUTRAL, False, "left")

    def number(v):
        return (f"{v:+.4f}" if abs(v) < 0.0005 else f"{v:+.3f}").replace("-", "−")

    for left, split, heading in [(135, "history", "H   Patient folds"), (285, "site", "S   Source folds")]:
        d = t.loc[(split, "Direct"), :].loc[idx]
        p = t.loc[(split, "Contrast"), :].loc[idx]
        label(ax, left + 75, 9, heading, 9.7, INK, True)
        segment(ax, [(left + 2, 16), (left + 148, 16)], TEAL, 1)
        label(ax, left + 16, 29, "MSE", 8.2, NEUTRAL, True)
        label(ax, left + 49, 29, "ΔMSE", 8.2, NEUTRAL, True)
        label(ax, left + 107, 23, "Paired 95% interval", 7.9, NEUTRAL)

        def xx(x, left=left):
            return left + 68 + 78 * (x + 0.04) / 0.21

        for pos, txt in [(0, "0"), (0.08, ".08"), (0.16, ".16")]:
            label(ax, xx(pos), 35, txt, 7.7, NEUTRAL)
            segment(
                ax,
                [(xx(pos), top - 3), (xx(pos), bottom)],
                NEUTRAL if pos == 0 else RULE,
                0.7 if pos == 0 else 0.45,
                1.5,
            )
        for j, key in enumerate(idx):
            v = d.loc[key]
            a = v.mse_gain
            col = TEAL if a >= 0 else RUST
            cy = top + (j + 0.5) * dy
            label(ax, left + 28, cy, f"{p.loc[key, 'mse']:.3f}", 7.9, INK, False, "right")
            label(ax, left + 62, cy, number(a), 7.9, col, False, "right")
            segment(ax, [(xx(v.direct_gain_lo), cy), (xx(v.direct_gain_hi), cy)], NEUTRAL, 0.84, 2)
            ax.plot(xx(a), cy, marker="o" if a >= 0 else "D", color=col, ms=3.55, mew=0.32, mec="white", zorder=3)
    label(ax, 476, 9, "CPTAC", 9.7, INK, True)
    segment(ax, [(437, 16), (515, 16)], BLUE, 1)
    label(ax, 455, 29, "r", 8.6, NEUTRAL, True)
    label(ax, 494, 29, "Δr", 8.6, NEUTRAL, True)
    d = t.loc[("external", "Direct"), :].loc[idx]
    p = t.loc[("external", "Contrast"), :].loc[idx]
    for j, k in enumerate(idx):
        cy = top + (j + 0.5) * dy
        delta = p.loc[k, "pcc"] - d.loc[k, "pcc"]
        label(ax, 466, cy, f"{p.loc[k, 'pcc']:.3f}", 7.9, INK, False, "right")
        label(ax, 508, cy, number(delta), 7.9, BLUE if delta >= 0 else RUST, False, "right")
    for x in [134, 284, 434]:
        segment(ax, [(x, top - 2), (x, bottom)], RULE, 0.65, 2)
    for y in [top - 1, bottom]:
        segment(ax, [(0, y), (516, y)], NEUTRAL, 0.65, 2)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=ROOT / "paper", type=Path)
    ap.add_argument("--preview", type=Path, help="Optional local folder for proof images")
    ap.add_argument("--svg", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)
    for draw in (pipeline, effects, selection, pathways):
        f = draw()
        base = draw.__name__
        f.savefig(args.out / (base + ".pdf"), metadata={"CreationDate": None, "Creator": "Matplotlib", "Author": ""})
        if args.svg:
            f.savefig(args.out / (base + ".svg"), metadata={"Date": None})
        if args.preview:
            f.savefig(args.preview / (base + ".png"), dpi=195)
        plt.close(f)


if __name__ == "__main__":
    main()
