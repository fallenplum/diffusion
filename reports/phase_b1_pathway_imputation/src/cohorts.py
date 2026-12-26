"""Build the study's de-identified, row-aligned input files from local data.

No network requests, automatic downloads or identifier exports. All arrays,
including Gram matrices, belong in a private, access-controlled directory.
"""

import argparse
from pathlib import Path
from collections import Counter, defaultdict
import io
import json
import zipfile
import tarfile
import time
import h5py
import numpy as np
import pandas as pd
import gseapy as gp


def score(expr, sets):
    res = gp.ssgsea(
        data=expr,
        gene_sets=sets,
        outdir=None,
        sample_norm_method="rank",
        correl_norm_type="rank",
        weight=0.25,
        min_size=15,
        max_size=500,
        permutation_num=0,
        seed=42,
        threads=1,
        no_plot=True,
    ).res2d
    return res.pivot(index="Name", columns="Term", values="ES").loc[expr.columns, list(sets)].to_numpy(float)


def read_coad(path):
    rna = pd.read_csv(path, sep="\t", index_col=0)
    rna.index = rna.index.str.upper().str.strip()
    rna.columns = rna.columns.astype(str).str.strip()
    assert rna.index.is_unique and rna.columns.is_unique and np.isfinite(rna.values).all()
    return rna


def pack(root, tab, ids, encoder, out):
    t = time.time()
    if encoder == "conch":
        tab = tab[tab.status == "EXACT_SLIDE_MATCH"]
    dim = {"conch": 768, "uni": 1536}[encoder]
    idx = {p: i for i, p in enumerate(ids)}
    assert set(tab.patient_id) == set(ids)
    tab = tab.assign(patient=tab.patient_id.map(idx)).sort_values(["patient", "filename"])
    counts = tab[encoder + "_n_patches"].to_numpy(int)
    nsum = counts.sum()
    start = np.r_[0, counts.cumsum()]
    with h5py.File(out / (encoder + ".h5"), "w") as dst:
        dst["patient"] = tab.patient.to_numpy(int)
        dst["start"] = start
        dst["count"] = counts
        features = dst.create_dataset("x", shape=(int(start[-1]), dim), dtype="f2")
        coords = dst.create_dataset("xy", shape=(int(start[-1]), 2), dtype="i4")
        avg = dst.create_dataset("mean", shape=(len(counts), dim), dtype="f4")
        std = dst.create_dataset("sd", shape=(len(counts), dim), dtype="f4")
        steps = []
        for i, r in enumerate(tab.itertuples()):
            path = root / r.project / r.filename
            with h5py.File(path, "r") as h:
                x = h["features"][()].reshape(-1, dim)
                xy = h["coords"][()].reshape(-1, 2)
                step = int(h["coords"].attrs["patch_size_level0"])
                steps.append(step)
            assert len(x) == len(xy) == counts[i] and xy.min() >= 0
            assert np.isfinite(x).all() and np.all((xy - xy.min(axis=0)) % step == 0)
            avg[i] = x.mean(0)
            std[i] = x.std(0)
            features[start[i] : start[i + 1]] = x.astype(np.float16)
            coords[start[i] : start[i + 1]] = xy.astype(np.int32)
            if i % 100 == 0:
                print(encoder, i, "of", len(tab), "elapsed", round(time.time() - t, 1), flush=True)
        dst["step"] = np.array(steps)
    print(
        encoder,
        len(tab),
        nsum,
        "patches, retained",
        start[-1],
        "steps",
        set(steps),
        "elapsed",
        round(time.time() - t, 1),
        flush=True,
    )


def specimen_index(path):
    """Read the authorized local ESAC CO.json (or its table or containing ZIP).

    No requests. Different specimens can link to the same image, so keep all
    specimen types and never decide based on a first match.
    """
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, dtype=str, keep_default_na=False)

    def subset(row):
        return {
            k.lower(): v
            for k, v in row.items()
            if isinstance(v, (dict, list)) or k.lower() in {"case_id", "image_path", "specimen_type"}
        }

    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as arc, arc.open("MetadataFromTCIAJSONAPIDownload_CPTAC2/CO.json") as f:
            tree = json.load(f, object_hook=subset)
    else:
        with path.open(encoding="utf-8-sig") as f:
            tree = json.load(f, object_hook=subset)

    def walk(node, case="", label=""):
        if isinstance(node, dict):
            case = node.get("case_id", case)
            label = node.get("specimen_type", label)
            if node.get("image_path"):
                yield str(case), str(node["image_path"]).split("/")[-1].split(".svs")[0], str(label)
            for child in node.values():
                yield from walk(child, case, label)
        elif isinstance(node, list):
            for child in node:
                yield from walk(child, case, label)

    return pd.DataFrame(walk(tree), columns=["case", "slide", "type"])


def cptac_images(root, ids, index, output):
    """Case-level matching only. The index is optional for the specimen-type audit."""
    lookup = {}
    indexed_cases = defaultdict(set)
    confirmed, conflicting = set(), set()
    if index is not None:
        data = specimen_index(index)
        for (case, slide), f in data.groupby(["case", "slide"]):
            lookup[case, slide] = set(f.type)
            indexed_cases[slide].add(case)
    cases = {key: i for i, key in enumerate(ids)}
    stepinfo = Counter()
    status = Counter()
    gaps = Counter()
    found = set()
    assets = []
    bags = defaultdict(list)
    totals = 0
    with tarfile.open(root / "uni.tar.gz", mode="r|gz") as files, h5py.File(output, "w") as dest:
        data = dest.create_dataset("x", (0, 1536), maxshape=(None, 1536), chunks=(512, 1536), dtype="f2")
        coords = dest.create_dataset("xy", (0, 2), maxshape=(None, 2), chunks=(8192, 2), dtype="i4")
        summary = {k: [] for k in ["count", "step", "mean", "sd"]}
        for entry in files:
            if not entry.isfile() or not entry.name.endswith(".h5"):
                continue
            stem = Path(entry.name).stem
            case, slide = stem.split("-", 1)
            assert stem not in found
            found.add(stem)
            bags[case].append(stem)
            labels = lookup.get((case, slide), lookup.get((case, stem), set()))
            links = indexed_cases.get(slide, set()) | indexed_cases.get(stem, set())
            if links and links != {case}:
                conflicting.add(stem)
            elif links and case in cases:
                confirmed.add(case)
            annot = "ambiguous" if len(labels) > 1 else next(iter(labels), "unknown")
            status["RNA" if case in cases else "unmatched", annot] += 1
            if case not in cases:
                continue
            with h5py.File(io.BytesIO(files.extractfile(entry).read()), "r") as h:
                x = h["features"][()].reshape(-1, 1536)
                xy = h["coords"][()].reshape(-1, 2)
                att = h["coords"].attrs
                st = int(att.get("step_size", att["patch_size"]))
                level = int(att["patch_level"])
                stepinfo[(level, int(att["patch_size"]), st, float(att.get("custom_downsample", 1)))] += 1
                assert level == 0 and len(x) == len(xy) and np.isfinite(x).all()
            n = len(x)
            if n < 2:
                gaps["fewer_than_2"] += 1
                continue
            # Record offsets. Subsequent edge construction uses exact coordinate increments.
            if len(np.unique(xy, axis=0)) < n:
                gaps["duplicate_sites"] += 1
            if np.any((xy - xy.min(0)) % st):
                gaps["multiple_offsets"] += 1
            coordset = set(map(tuple, xy))
            ne = sum((x0 + st, y0) in coordset for x0, y0 in xy) + sum((x0, y0 + st) in coordset for x0, y0 in xy)
            if not ne:
                gaps["no_edges"] += 1
            assets.append(case)
            summary["count"].append(n)
            summary["step"].append(st)
            summary["mean"].append(x.mean(0))
            summary["sd"].append(x.std(0))
            data.resize(totals + n, axis=0)
            coords.resize(totals + n, axis=0)
            data[totals : totals + n] = x.astype("f2")
            coords[totals : totals + n] = xy
            totals += n
            if len(found) % 50 == 0:
                print("files", len(found), "slides in pairs", len(assets), "tiles", totals, flush=True)
        ordered = sorted(set(assets))
        dest["patient"] = np.array([ordered.index(p) for p in assets])
        dest["start"] = np.r_[0, np.cumsum(summary["count"])]
        for field, arr in summary.items():
            dest[field] = np.array(arr)
        count = np.array(summary["count"])

    assert ordered == sorted(ids) and len(assets) == 223
    assert not gaps["no_edges"] and not gaps["duplicate_sites"]
    print("Retain all paired cases and slides regardless of index ambiguity.")
    print(
        "archive slides/cases",
        len(found),
        len(bags),
        "RNA",
        len(ids),
        "matched slides/cases",
        len(assets),
        len(ordered),
    )
    print("case distributions by no. slides", Counter(Counter(assets).values()))
    print(
        "tiles",
        totals,
        "min/median/max",
        np.min(count),
        np.median(count),
        np.max(count),
        "steps",
        stepinfo,
        "grid issues",
        gaps,
    )
    print("Index linkage", status, flush=True)
    if index is not None:
        print("RNA cases with indexed slides", len(confirmed), "conflicting archive mappings", len(conflicting))


def rank_gram(frame):
    z = frame.rank(axis=0, method="average").T.to_numpy() / len(frame)
    z -= 0.5
    return z @ z.T / z.shape[1]


def extra_table(uni, ids, raw):
    files = sorted(uni.glob("TCGA-*/*.h5"))
    primary = {c[:12] for c in raw.columns if c.endswith("-01")}
    extra = sorted((primary & {p.name[:12] for p in files}) - set(ids))
    assert len(extra) == 45
    rows = []
    for f in files:
        patient = f.name[:12]
        if patient not in extra:
            continue
        with h5py.File(f) as h:
            n = int(np.prod(h["features"].shape[:-1]))
        rows.append(dict(patient_id=patient, project=f.parent.name, filename=f.name, uni_n_patches=n))
    tab = pd.DataFrame(rows).sort_values("patient_id")
    assert list(tab.patient_id) == extra
    return extra, tab


def tcga_metadata(base, ids, extra):
    samples = pd.read_csv(
        base / "data_clinical_sample.txt",
        sep="\t",
        comment="#",
        usecols=["SAMPLE_ID", "TISSUE_SOURCE_SITE_CODE", "SAMPLE_TYPE"],
        dtype=str,
    ).set_index("SAMPLE_ID")
    samples = samples.loc[[s + "-01" for s in ids + extra]]
    assert (samples.SAMPLE_TYPE == "Primary").all()
    sites = samples.TISSUE_SOURCE_SITE_CODE
    assert not sites.isna().any()
    levels = sorted(sites.iloc[: len(ids)].unique())
    levels += sorted(set(sites) - set(levels))
    site = np.array([levels.index(v) for v in sites])
    project = pd.read_csv(
        base / "data_clinical_patient.txt",
        sep="\t",
        comment="#",
        usecols=["PATIENT_ID", "CANCER_TYPE_ACRONYM"],
        dtype=str,
    )
    dx = project.set_index("PATIENT_ID").loc[ids + extra, "CANCER_TYPE_ACRONYM"]
    assert set(dx) == {"COAD", "READ"}
    return site, (dx.values == "READ")


def run(args):
    out = args.out
    for p in [out, out / "extension", out / "coad"]:
        p.mkdir(exist_ok=True, parents=True)
    tab = pd.read_csv(args.folds, usecols=["patient_id", "fold"], dtype={"patient_id": str})
    ids = list(tab.patient_id.str.strip().str.upper())
    fold = tab.fold.to_numpy(int)
    assert len(ids) == len(set(ids)) == 512 and set(fold) == {1, 2, 3, 4, 5}
    with np.load(args.titan, allow_pickle=False) as z:
        titan = pd.DataFrame(z["native"], index=pd.Index(z["patient_ids"].astype(str)).str.strip().str.upper())
    assert titan.index.is_unique and set(titan.index) == set(ids)
    x = titan.loc[ids].to_numpy(dtype="f")
    assert x.shape == (512, 768)
    base = args.tcga
    mat = pd.read_csv(base / "data_mrna_seq_v2_rsem.txt", sep="\t", low_memory=False)
    extra, tabx = extra_table(args.uni, ids, mat)
    site, rect = tcga_metadata(base, ids, extra)
    # The assay panel is pre-specified by the historical cohort. No learned gene filtering.
    n = len(ids)
    obs = mat[[s + "-01" for s in ids + extra]]
    na = obs.iloc[:, :n].isna()
    assert set(na.sum()) == {0, 3024}
    keep = ~na.any(axis=1)
    symbols = mat.loc[keep, "Hugo_Symbol"].fillna("").str.upper().str.strip()
    rna = obs.loc[keep].groupby(symbols).mean().drop(index=["", "NAN"], errors="ignore")
    assert len(rna) == 17496 and np.isfinite(rna.values).all()
    table = pd.read_csv(args.genes, dtype=str).fillna("")
    sets = {k: sorted(set(table[k].str.strip().str.upper()) - {""}) for k in table}
    names = np.array(list(sets))
    assert len(names) == 50
    y = score(rna, sets)
    assert np.isfinite(y).all()
    if args.paired is not None:
        with np.load(args.paired, allow_pickle=False) as prev:
            assert list(prev["ids"]) == ids and list(prev["names"]) == list(names)
            np.testing.assert_array_equal(fold, prev["fold"].astype(int))
            np.testing.assert_allclose(y[:n], prev["Y"], rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(x, prev["X"], atol=1e-6)
        print("Original target, feature, pathway and fold alignment verified.")
    np.savez(
        out / "meta.npz",
        titan=x,
        y=y[:n],
        fold=fold,
        site=site[:n],
        rect=rect[:n],
        mask=na.any().to_numpy(),
        names=names,
    )
    np.savez(out / "extension/extra45.npz", y=y[n:], site=site[n:], rect=rect[n:])
    src = rna.iloc[:, :n]
    gram = {"original": rank_gram(src)}
    coverage = pd.DataFrame(
        {
            "pathway": names,
            "signature": [len(v) for v in sets.values()],
            "tcga": [len(set(v) & set(src.index)) for v in sets.values()],
        }
    )
    print(
        "GSEApy",
        gp.__version__,
        "patients",
        n,
        len(extra),
        "TCGA symbols",
        len(src),
        "sources",
        len(set(site[:n])),
        "missing panel",
        int(na.any().sum()),
        flush=True,
    )
    if args.cptac is not None:
        ext = read_coad(args.cptac / "rna.cct.gz")
        assert ext.shape == (13482, 106) and set(ext.columns).isdisjoint(ids + extra)
        cids = sorted(ext.columns)
        symbols = sorted(set(src.index) & set(ext.index))
        assert len(symbols) == 11720
        coverage["shared"] = [len(set(v) & set(symbols)) for v in sets.values()]
        assert coverage.shared.min() >= 15
        source = score(src.loc[symbols], sets)
        target = score(ext.loc[symbols, cids], sets)
        gram["shared"] = rank_gram(src.loc[symbols])
        np.savez(out / "coad/targets.npz", source=source, y=target, names=names)
        print("CPTAC-COAD", len(cids), "shared symbols", len(symbols), flush=True)
    np.savez(out / "coad/rna_kernel.npz", **gram)
    coverage.to_csv(out / "gene_coverage.csv", index=False)
    if args.labels_only:
        return
    columns = ["filename", "project", "patient_id", "status", "uni_n_patches", "conch_n_patches"]
    manifest = pd.read_csv(args.manifest, usecols=columns)
    pack(args.uni, manifest, ids, "uni", out)
    pack(args.uni, tabx, extra, "uni", out / "extension")
    if args.conch:
        pack(args.conch, manifest, ids, "conch", out)
    if args.cptac is not None:
        cptac_images(args.cptac, cids, args.specimens, out / "coad/uni.h5")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["tcga", "folds", "genes", "titan", "uni"]:
        p.add_argument("--" + key, required=True, type=Path)
    for key in ["paired", "conch", "cptac", "specimens", "manifest"]:
        p.add_argument("--" + key, type=Path)
    p.add_argument("--out", type=Path, default=Path("private"))
    p.add_argument("--labels-only", action="store_true")
    args = p.parse_args()
    if not args.labels_only and args.manifest is None:
        p.error("Supply --manifest with the historical slide list, or use --labels-only.")
    run(args)
