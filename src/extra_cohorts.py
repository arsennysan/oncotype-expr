"""Stage 11: Broaden external validation with two contrasting non-TCGA cohorts:

1. PCAWG / ICGC (strictly non-US / non-TCGA international donors):
   - Australia (OV-AU, PACA-AU), Europe (RECA-EU), Japan (LIRI-JP HCC & CHOL),
     Germany (MALY-DE DLBC), and UK (ESAD-UK) on a unified TopHat+STAR FPKM-UQ pipeline.
   - Adds 4 primary-tumour cancer types absent from CPTAC-3 (OV, LIHC, CHOL, DLBC/ESCA).
2. CCLE / DepMap 2019 (pure cancer cell lines grown in vitro):
   - ~700 cancer cell lines across ~22 TCGA types with ZERO surrounding normal organ tissue,
     stroma, or immune infiltrate — the exact biological opposite of low-purity metastases.

Evaluates the cached Stage 3 / 9 / 10 models without any retraining or tuning:
    python -m src.extra_cohorts
"""
from __future__ import annotations

import json
import sys
import tarfile
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.download import fetch
from src.ensemble import blend_proba, calibration_stats, selective_stats, temperature_scale
from src.external import align, collapse_to_symbols, ensembl_to_symbol, quantile_to_reference, reference_profile, score
from src.mixtures import paired_test
from src.predict import load_model

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
EXT = ROOT / "data" / "external"
RESULTS = ROOT / "results"

PCAWG_HUB = "https://pcawg.xenahubs.net/download/"
PCAWG_FILES = {
    "pcawg_fpkm_uq.tsv": (PCAWG_HUB, "tophat_star_fpkm_uq.v2_aliquot_gl.sp.log", 683_266_402),
    "pcawg_project_code_sp.tsv": (PCAWG_HUB, "project_code_sp", 100_807),
    "pcawg_pcawg_specimen_histology_August2016_v9.tsv": (PCAWG_HUB, "pcawg_specimen_histology_August2016_v9", 475_691),
    "pcawg_sp_specimen_type.tsv": (PCAWG_HUB, "sp_specimen_type", 226_299),
}
CCLE_HUB = "https://datahub.assets.cbioportal.org/"
CCLE_TARBALL = ("ccle_broad_2019.tar.gz", "ccle_broad_2019.tar.gz", 501_915_892)

# Pre-registered OncoTree -> TCGA mapping for CCLE cell lines (fixed before scoring any model).
CCLE_ONCOTREE = {
    "ACC": {"ACC"},
    "BLCA": {"BLCA"},
    "BRCA": {"BRCA"}, "IDC": {"BRCA"}, "ILC": {"BRCA"},
    "CESC": {"CESC"}, "CEAD": {"CESC"}, "CERVIX": {"CESC"},
    "CHOL": {"CHOL"}, "EHCH": {"CHOL"}, "IHCH": {"CHOL"},
    "COADREAD": {"COAD", "READ"},
    "DLBCLNOS": {"DLBC"},
    "ESCA": {"ESCA"}, "ESCC": {"ESCA"},
    "GBM": {"GBM"}, "GB": {"GBM"},
    "ASTR": {"LGG", "GBM"}, "ODG": {"LGG", "GBM"}, "HGGNOS": {"LGG", "GBM"},
    "HNSC": {"HNSC"}, "OCSC": {"HNSC"}, "LXSC": {"HNSC"},
    "CCRCC": {"KIRC"},
    "RCC": {"KIRC", "KIRP", "KICH"}, "KIDNEY": {"KIRC", "KIRP", "KICH"},
    "HCC": {"LIHC"},
    "LUAD": {"LUAD"},
    "LUSC": {"LUSC"},
    "NSCLC": {"LUAD", "LUSC"}, "LCLC": {"LUAD", "LUSC"}, "LUAS": {"LUAD", "LUSC"}, "LUNG": {"LUAD", "LUSC"},
    "PLMESO": {"MESO"},
    "HGSOC": {"OV"}, "CCOV": {"OV"}, "OVT": {"OV"}, "OVARY": {"OV"}, "MOV": {"OV"}, "MXOV": {"OV"}, "EOV": {"OV"},
    "PAAD": {"PAAD"},
    "PRAD": {"PRAD"},
    "ES": {"SARC"}, "OS": {"SARC"}, "ARMS": {"SARC"}, "RMS": {"SARC"}, "ERMS": {"SARC"},
    "SYNS": {"SARC"}, "LMS": {"SARC"}, "CHS": {"SARC"}, "FIBS": {"SARC"},
    "SKCM": {"SKCM"},
    "STAD": {"STAD"}, "SSRCC": {"STAD"}, "USTAD": {"STAD"}, "DSTAD": {"STAD"},
    "THAP": {"THCA"}, "THFO": {"THCA"}, "THPA": {"THCA"}, "THCA": {"THCA"},
    "UCEC": {"UCEC"},
    "UM": {"UVM"},
}

# Coarse display group for CCLE per-cancer-type reporting.
CCLE_GROUP = {
    "LUAD": "LUAD", "LUSC": "LUSC", "NSCLC": "LUNG", "LCLC": "LUNG", "LUAS": "LUNG", "LUNG": "LUNG",
    "COADREAD": "COLO", "SKCM": "SKCM", "BRCA": "BRCA", "IDC": "BRCA", "ILC": "BRCA",
    "PAAD": "PAAD", "BLCA": "BLCA", "ESCC": "ESCA", "ESCA": "ESCA", "UCEC": "UCEC",
    "HCC": "LIHC", "GBM": "GBM", "GB": "GBM", "ASTR": "GLIOMA", "ODG": "GLIOMA", "HGGNOS": "GLIOMA",
    "RCC": "KDNY", "CCRCC": "KIRC", "KIDNEY": "KDNY", "STAD": "STAD", "SSRCC": "STAD",
    "USTAD": "STAD", "DSTAD": "STAD", "DLBCLNOS": "DLBC", "PLMESO": "MESO",
    "HGSOC": "OV", "CCOV": "OV", "OVT": "OV", "OVARY": "OV", "MOV": "OV", "MXOV": "OV", "EOV": "OV",
    "HNSC": "HNSC", "OCSC": "HNSC", "LXSC": "HNSC",
    "ES": "SARC", "OS": "SARC", "ARMS": "SARC", "RMS": "SARC", "ERMS": "SARC",
    "SYNS": "SARC", "LMS": "SARC", "CHS": "SARC", "FIBS": "SARC",
    "EHCH": "CHOL", "IHCH": "CHOL", "CHOL": "CHOL", "PRAD": "PRAD",
    "THAP": "THCA", "THFO": "THCA", "THPA": "THCA", "THCA": "THCA",
    "CESC": "CESC", "CEAD": "CESC", "CERVIX": "CESC", "UM": "UVM", "ACC": "ACC",
}


def map_pcawg_type(histology_abbrev: str, tumour_hist_type: str = "") -> set[str] | None:
    """Map one non-US PCAWG histology to allowed TCGA cancer types, or None if no counterpart."""
    h = str(histology_abbrev).strip()
    t = str(tumour_hist_type).strip().lower()
    direct = {
        "Ovary-AdenoCA": {"OV"},
        "Panc-AdenoCA": {"PAAD"},
        "Kidney-RCC": {"KIRC", "KIRP", "KICH"},
        "Liver-HCC": {"LIHC"},
        "Biliary-AdenoCA": {"CHOL"},
        "Eso-AdenoCA": {"ESCA"},
    }
    if h in direct:
        return set(direct[h])
    if h == "Lymph-BNHL" and "large b-cell" in t:
        return {"DLBC"}
    return None


def map_ccle_type(oncotree_code: str) -> set[str] | None:
    """Map one CCLE OncoTree code to allowed TCGA cancer types, or None if not in TCGA."""
    code = str(oncotree_code).strip().upper()
    return set(CCLE_ONCOTREE[code]) if code in CCLE_ONCOTREE else None


def load_pcawg_non_tcga() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load strictly non-US (non-TCGA) PCAWG tumour RNA-seq profiles."""
    EXT.mkdir(parents=True, exist_ok=True)
    for name, (hub, remote, size) in PCAWG_FILES.items():
        fetch(name, remote, size, hub=hub, dest=EXT)

    proj = pd.read_csv(EXT / "pcawg_project_code_sp.tsv", sep="\t")
    hist = pd.read_csv(EXT / "pcawg_pcawg_specimen_histology_August2016_v9.tsv", sep="\t")
    stype = pd.read_csv(EXT / "pcawg_sp_specimen_type.tsv", sep="\t")
    id_col = proj.columns[0]
    m = proj.merge(hist, on=id_col, how="left").merge(stype, on=id_col, how="left").drop_duplicates(id_col)

    with open(EXT / "pcawg_fpkm_uq.tsv", "r") as f:
        header = f.readline().rstrip("\n").split("\t")
    expr_cols = set(header[1:])

    m = m[m[id_col].isin(expr_cols)].copy()
    # Strictly exclude all *-US projects so zero TCGA donors can appear.
    m = m[~m["dcc_project_code"].astype(str).str.endswith("-US")].copy()
    m = m[~m["dcc_specimen_type"].astype(str).str.contains("Normal", case=False, na=False)].copy()
    m["allowed"] = [map_pcawg_type(h, t) for h, t in zip(m["histology_abbreviation"], m["tumour_histological_type"])]
    total_non_us = len(m)
    m = m.dropna(subset=["allowed"]).copy()
    print(f"  PCAWG non-US tumours with RNA-seq: {total_non_us}, with clean TCGA counterpart: {len(m)}")

    wanted = [header[0]] + [s for s in header[1:] if s in set(m[id_col])]
    expr = pd.read_csv(EXT / "pcawg_fpkm_uq.tsv", sep="\t", usecols=wanted, index_col=0,
                       dtype={s: np.float32 for s in wanted[1:]})
    probemap = pd.read_csv(EXT / "gencode_v36.probemap", sep="\t")
    expr = collapse_to_symbols(expr, ensembl_to_symbol(expr.index, probemap))
    meta = m.set_index(id_col).loc[expr.index, ["dcc_project_code", "histology_abbreviation", "dcc_specimen_type", "allowed"]]
    meta = meta.assign(group=meta["dcc_project_code"].astype(str) + " (" + meta["histology_abbreviation"].astype(str) + ")")
    return expr, meta


def load_ccle() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load CCLE / DepMap 2019 cancer cell line RNA-seq RPKM profiles."""
    EXT.mkdir(parents=True, exist_ok=True)
    rpkm_path = EXT / "ccle_data_mrna_seq_rpkm.txt"
    clin_path = EXT / "ccle_data_clinical_sample.txt"
    if not (rpkm_path.exists() and clin_path.exists()):
        name, remote, size = CCLE_TARBALL
        fetch(name, remote, size, hub=CCLE_HUB, dest=EXT)
        with tarfile.open(EXT / name, "r:gz") as tf:
            for member in tf.getnames():
                if any(k in member for k in ("data_mrna_seq_rpkm.txt", "data_clinical_sample.txt")):
                    out = EXT / ("ccle_" + Path(member).name)
                    with tf.extractfile(member) as src, open(out, "wb") as dst:
                        dst.write(src.read())

    clin = pd.read_csv(clin_path, sep="\t", comment="#")
    with open(rpkm_path, "r") as f:
        header = f.readline().rstrip("\n").split("\t")
    expr_cols = set(header[1:])

    clin = clin[clin["SAMPLE_ID"].isin(expr_cols)].drop_duplicates("SAMPLE_ID").copy()
    clin["allowed"] = [map_ccle_type(c) for c in clin["ONCOTREE_CODE"]]
    total_ccle = len(clin)
    clin = clin.dropna(subset=["allowed"]).copy()
    print(f"  CCLE cell lines with RNA-seq: {total_ccle}, with clean TCGA counterpart: {len(clin)}")

    wanted = [header[0]] + [s for s in header[1:] if s in set(clin["SAMPLE_ID"])]
    expr = pd.read_csv(rpkm_path, sep="\t", usecols=wanted, index_col=0,
                       dtype={s: np.float32 for s in wanted[1:]})
    expr = np.log2(np.clip(expr, 0.0, None) + 1.0).astype(np.float32)
    # Collapse duplicate HGNC symbols by highest mean expression.
    expr = expr.assign(_mean=expr.mean(axis=1)).sort_values("_mean", ascending=False)
    expr = expr[~expr.index.duplicated(keep="first")].drop(columns="_mean").T
    meta = clin.set_index("SAMPLE_ID").loc[expr.index, ["ONCOTREE_CODE", "CANCER_TYPE_DETAILED", "PRIMARY_SITE", "allowed"]]
    meta = meta.assign(group=meta["ONCOTREE_CODE"].astype(str).str.strip().str.upper().map(CCLE_GROUP))
    return expr, meta


def eval_cohort_models(
    name: str,
    expr: pd.DataFrame,
    meta: pd.DataFrame,
    base_pipe,
    base_genes: np.ndarray,
    base_tf: np.ndarray,
    lr_mix,
    lgbm_mix,
    mix_genes: np.ndarray,
    mix_tf: np.ndarray,
    w_logreg: float,
    temperature: float,
) -> dict:
    """Score Baseline LogReg, LogReg tuned mix, LightGBM tuned mix, and Ensemble on one cohort."""
    allowed = meta["allowed"].tolist()

    def normalise(genes, tf):
        X = align(expr, genes)
        sh = ~np.isnan(X).all(axis=0)
        X[:, sh] = quantile_to_reference(X[:, sh], reference_profile(tf[:, sh]))
        return X, int(sh.sum())

    X_base, base_cov = normalise(base_genes, base_tf)
    X_mix, mix_cov = normalise(mix_genes, mix_tf)

    p_base = base_pipe.predict_proba(X_base)
    p_lr = lr_mix.predict_proba(X_mix)
    p_lg = lgbm_mix.predict_proba(X_mix)
    p_ens = blend_proba(p_lr, p_lg, w_logreg)
    p_cal = temperature_scale(p_ens, temperature)

    cls_base = base_pipe.classes_
    cls_mix = lr_mix.classes_
    probas = {
        "logreg_tumours_only": (p_base, cls_base),
        "logreg_tuned_mix": (p_lr, cls_mix),
        "lgbm_tuned_mix": (p_lg, cls_mix),
        "ensemble": (p_cal, cls_mix),
    }

    out = {
        "n_samples": int(len(meta)),
        "shared_genes_present": mix_cov,
        "shared_genes_total": int(len(mix_genes)),
        "models": {},
        "paired_tests": {},
    }
    preds = {}
    for mname, (p, cls) in probas.items():
        pred = cls[p.argmax(axis=1)]
        preds[mname] = pred
        hit = np.array([pr in a for pr, a in zip(pred, allowed)])
        d = meta.assign(correct=hit, predicted=pred)
        by_group = (
            d.groupby("group").correct.agg(["mean", "sum", "count"])
            .rename(columns={"mean": "accuracy", "sum": "correct", "count": "n"})
            .sort_values("n", ascending=False).reset_index()
        )
        by_group["accuracy"] = by_group["accuracy"].round(3)
        entry = {
            "overall": score(pred, p, cls, allowed),
            "by_group": by_group.to_dict("records"),
        }
        if mname == "ensemble":
            entry["calibration"] = calibration_stats(p, cls, allowed)
            entry["selective"] = selective_stats(p, cls, allowed)
        out["models"][mname] = entry
        print(f"  {name:14s} {mname:20s} acc {entry['overall']['accuracy']:.3f} (top-3 {entry['overall']['top3_accuracy']:.3f})")

    for label, a, b in (
        ("base_vs_lr_mix", "logreg_tumours_only", "logreg_tuned_mix"),
        ("base_vs_ensemble", "logreg_tumours_only", "ensemble"),
        ("lr_mix_vs_lgbm_mix", "logreg_tuned_mix", "lgbm_tuned_mix"),
    ):
        out["paired_tests"][label] = paired_test(preds[a], preds[b], allowed)
        pt = out["paired_tests"][label]
        print(f"    paired {label:18s}: {pt['only_first_correct']} vs {pt['only_second_correct']} (p={pt['p_value']:.4f})")
    return out


def plot_extra_cohorts_overview(extra: dict, path: Path):
    """Two-panel figure: grand panorama across all 6 cohorts (left) + PCAWG non-TCGA by international project (right)."""
    tm = json.loads((RESULTS / "tune_mixtures.json").read_text())
    ens = json.loads((RESULTS / "ensemble.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: 6-cohort grand panorama
    cohorts = [
        ("TCGA\ntest", tm["models"]["logreg_tumours_only"]["tcga_test"]["accuracy"],
         tm["models"]["logreg_tuned_mix"]["tcga_test"]["accuracy"],
         tm["models"]["lgbm_tuned_mix"]["tcga_test"]["accuracy"],
         ens["cohorts"]["tcga_test"]["ensemble"]["accuracy"]),
        ("CPTAC-3\n(primary)", tm["models"]["logreg_tumours_only"]["cptac3"]["accuracy"],
         tm["models"]["logreg_tuned_mix"]["cptac3"]["accuracy"],
         tm["models"]["lgbm_tuned_mix"]["cptac3"]["accuracy"],
         ens["cohorts"]["cptac3"]["ensemble"]["accuracy"]),
        ("PCAWG\nnon-TCGA", extra["pcawg_non_tcga"]["models"]["logreg_tumours_only"]["overall"]["accuracy"],
         extra["pcawg_non_tcga"]["models"]["logreg_tuned_mix"]["overall"]["accuracy"],
         extra["pcawg_non_tcga"]["models"]["lgbm_tuned_mix"]["overall"]["accuracy"],
         extra["pcawg_non_tcga"]["models"]["ensemble"]["overall"]["accuracy"]),
        ("MET500\n(met.)", tm["models"]["logreg_tumours_only"]["met500"]["accuracy"],
         tm["models"]["logreg_tuned_mix"]["met500"]["accuracy"],
         tm["models"]["lgbm_tuned_mix"]["met500"]["accuracy"],
         ens["cohorts"]["met500"]["ensemble"]["accuracy"]),
        ("POG570\n(met.)", tm["models"]["logreg_tumours_only"]["pog570"]["overall"]["accuracy"],
         tm["models"]["logreg_tuned_mix"]["pog570"]["overall"]["accuracy"],
         tm["models"]["lgbm_tuned_mix"]["pog570"]["overall"]["accuracy"],
         ens["cohorts"]["pog570"]["ensemble"]["accuracy"]),
        ("CCLE\n(cell lines)", extra["ccle"]["models"]["logreg_tumours_only"]["overall"]["accuracy"],
         extra["ccle"]["models"]["logreg_tuned_mix"]["overall"]["accuracy"],
         extra["ccle"]["models"]["lgbm_tuned_mix"]["overall"]["accuracy"],
         extra["ccle"]["models"]["ensemble"]["overall"]["accuracy"]),
    ]
    labels = [c[0] for c in cohorts]
    series = [
        ("LogReg base", "#9aa5a3", [c[1] for c in cohorts]),
        ("LogReg tuned mix", "#0a7466", [c[2] for c in cohorts]),
        ("LightGBM tuned mix", "#b8600e", [c[3] for c in cohorts]),
        ("Ensemble", "#2a6f97", [c[4] for c in cohorts]),
    ]
    x = np.arange(len(cohorts))
    w = 0.8 / len(series)
    for i, (lbl, col, vals) in enumerate(series):
        ax1.bar(x + (i - (len(series) - 1) / 2) * w, vals, w, label=lbl, color=col)
    ax1.set_xticks(x, labels, fontsize=8.5)
    ax1.set_ylim(0, 1.07)
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Grand benchmark: primary tumours, metastases, and pure cell lines", pad=22)
    ax1.legend(ncol=4, fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, 1.10), frameon=False)
    ax1.grid(axis="y", alpha=0.3)

    # Right: PCAWG non-TCGA by international project
    pcawg_base = {r["group"]: r for r in extra["pcawg_non_tcga"]["models"]["logreg_tumours_only"]["by_group"]}
    pcawg_ens = {r["group"]: r for r in extra["pcawg_non_tcga"]["models"]["ensemble"]["by_group"]}
    pcawg_lgbm = {r["group"]: r for r in extra["pcawg_non_tcga"]["models"]["lgbm_tuned_mix"]["by_group"]}
    order = [r["group"] for r in extra["pcawg_non_tcga"]["models"]["logreg_tumours_only"]["by_group"]]
    y = np.arange(len(order))
    h = 0.26
    ax2.barh(y + h, [pcawg_base[g]["accuracy"] for g in order], h, color="#9aa5a3", label="LogReg base")
    ax2.barh(y, [pcawg_ens[g]["accuracy"] for g in order], h, color="#2a6f97", label="Ensemble")
    ax2.barh(y - h, [pcawg_lgbm[g]["accuracy"] for g in order], h, color="#b8600e", label="LightGBM tuned mix")
    ax2.set_yticks(y, [f"{g}\n(n={pcawg_base[g]['n']})" for g in order], fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.06)
    ax2.set_xlabel("Accuracy")
    ax2.set_title("PCAWG non-TCGA by international cohort", pad=22)
    ax2.legend(ncol=3, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.10), frameon=False)
    ax2.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ccle_breakdown(extra: dict, path: Path):
    """Per-cancer-type accuracy on CCLE pure cancer cell lines (groups with n >= 15)."""
    base_rows = [r for r in extra["ccle"]["models"]["logreg_tumours_only"]["by_group"] if r["n"] >= 15]
    mix_map = {r["group"]: r["accuracy"] for r in extra["ccle"]["models"]["logreg_tuned_mix"]["by_group"]}
    ens_map = {r["group"]: r["accuracy"] for r in extra["ccle"]["models"]["ensemble"]["by_group"]}
    order = [r["group"] for r in sorted(base_rows, key=lambda r: ens_map[r["group"]], reverse=True)]
    n_map = {r["group"]: r["n"] for r in base_rows}
    base_map = {r["group"]: r["accuracy"] for r in base_rows}

    x = np.arange(len(order))
    w = 0.27
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.bar(x - w, [base_map[g] for g in order], w, color="#9aa5a3", label="LogReg base (tumours only)")
    ax.bar(x, [mix_map[g] for g in order], w, color="#0a7466", label="LogReg tuned mix")
    ax.bar(x + w, [ens_map[g] for g in order], w, color="#2a6f97", label="Ensemble (w=0.8)")
    ax.set_xticks(x, [f"{g}\n(n={n_map[g]})" for g in order], fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("CCLE cell line accuracy")
    ax.set_title("CCLE pure cancer cell lines (0% normal tissue): accuracy by cancer type", pad=22)
    ax.legend(ncol=3, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 1.10), frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    t0 = time.time()
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)

    base_pipe, base_genes = load_model()
    tuned = joblib.load(DATA / "tuned_mix_models.joblib")
    lr_mix, lgbm_mix, mix_genes = tuned["logreg_tuned_mix"], tuned["lgbm_tuned_mix"], np.asarray(tuned["genes"])
    ens_design = json.loads((RESULTS / "ensemble.json").read_text())["design"]
    w_logreg, temperature = float(ens_design["w_logreg"]), float(ens_design["temperature"])

    samples = pd.read_csv(DATA / "samples.csv", dtype=str, keep_default_na=False)
    tcga = pd.read_pickle(DATA / "expression.pkl")
    train_ids = samples.loc[samples.split == "train", "sample"]

    def train_filled(genes):
        X = tcga.loc[train_ids, genes].to_numpy(np.float32)
        return np.where(np.isnan(X), np.nanmedian(X, axis=0), X)

    base_tf = train_filled(base_genes)
    mix_tf = train_filled(mix_genes)

    print("=== Cohort 1: PCAWG / ICGC non-TCGA international tumours ===")
    pcawg_expr, pcawg_meta = load_pcawg_non_tcga()
    pcawg_res = eval_cohort_models(
        "PCAWG non-US", pcawg_expr, pcawg_meta, base_pipe, base_genes, base_tf,
        lr_mix, lgbm_mix, mix_genes, mix_tf, w_logreg, temperature,
    )

    print("\n=== Cohort 2: CCLE / DepMap pure cancer cell lines ===")
    ccle_expr, ccle_meta = load_ccle()
    ccle_res = eval_cohort_models(
        "CCLE lines", ccle_expr, ccle_meta, base_pipe, base_genes, base_tf,
        lr_mix, lgbm_mix, mix_genes, mix_tf, w_logreg, temperature,
    )

    report = {"pcawg_non_tcga": pcawg_res, "ccle": ccle_res}
    plot_extra_cohorts_overview(report, RESULTS / "figures" / "extra_cohorts_overview.png")
    plot_ccle_breakdown(report, RESULTS / "figures" / "ccle_cell_lines_breakdown.png")

    out_path = RESULTS / "extra_cohorts.json"
    out_path.write_text(json.dumps(report, indent=2, default=float))
    print(f"\nSaved {out_path} and figures in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
