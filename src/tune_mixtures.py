"""Tune tumour/normal mixture augmentation on validation data, compare Logistic Regression vs
LightGBM, and run a blind evaluation on a second independent metastasis cohort (POG570).

Pre-registered design (fixed before scoring any model on MET500 or POG570):
1. Validation tuning (no test or external data touched):
   - Held-out synthetic metastasis benchmark: TCGA validation tumours blended with held-out
     GTEx donors at normal shares a in (0.2, 0.4, 0.6, 0.75), then quantile-normalised to
     the TCGA training reference profile (matching what external biopsies undergo).
   - Grid over mixture upper bound (0.6, 0.75, 0.85), copies per tumour (1, 2; plus 3 for the
     winning recipe), whether training mixtures are re-normalised to the TCGA reference profile
     (False, True), and L2 regularisation C (0.01, 0.1, 1.0) for the winning recipe.
   - Selection rule: highest mean macro-F1 on the normalised validation mixtures, subject to
     clean validation macro-F1 (a = 0) staying within 0.005 of the tumours-only baseline.
2. Model family comparison:
   - Fit LightGBM (tumours only) and LightGBM (+ the exact validation-chosen mixture recipe)
     on the same shared genes, to test whether non-linear trees handle tumour/normal mixtures
     better than a linear model across independent cohorts.
3. Single blind evaluation on all benchmarks:
   - TCGA test, TCGA metastases, CPTAC-3, MET500, and the never-before-touched POG570
     metastasis cohort (Pleasance et al., Nature Cancer 2020; BC Cancer).

    python -m src.tune_mixtures
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import accuracy_score, f1_score

from src.background import evaluate_all, load_external, load_setup
from src.download import fetch
from src.external import align, collapse_to_symbols, ensembl_to_symbol, quantile_to_reference, reference_profile, score
from src.mixtures import mix, mixtures, paired_test
from src.models import SEED, evaluate, lightgbm_pipeline, logistic_pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
EXT = ROOT / "data" / "external"
RESULTS = ROOT / "results"

BCGSC = "https://www.bcgsc.ca/downloads/POG570/"
POG_FILES = {
    "POG570_TPM_expression.txt.gz": (BCGSC, "POG570_TPM_expression.txt.gz", 33_653_416),
    "Table_S1_Demographics.xlsx": (BCGSC, "Table_S1_Demographics.xlsx", 60_707),
}

VAL_FRACTIONS = (0.2, 0.4, 0.6, 0.75)
MAX_CLEAN_DROP = 0.005

# Unambiguous POG570 ANALYSIS_COHORT -> TCGA types (fixed before looking at predictions).
POG_DIRECT = {
    "ACC": {"ACC"}, "BLCA": {"BLCA"}, "BRCA": {"BRCA"}, "CERV": {"CESC"}, "ESCA": {"ESCA"},
    "HCC": {"LIHC"}, "OV": {"OV"}, "PRAD": {"PRAD"}, "SARC": {"SARC"}, "SKCM": {"SKCM"},
    "THCA": {"THCA"}, "THYM": {"THYM"}, "UVM": {"UVM"},
}


def map_pog570_type(cohort: str, tumour_type: str) -> set[str] | None:
    """Map one POG570 (ANALYSIS_COHORT, TUMOUR_TYPE) pair to allowed TCGA types, or None if
    that histology has no clean TCGA solid-tumour counterpart (e.g. neuroendocrine, GIST, BCC)."""
    c = str(cohort).strip()
    t = str(tumour_type).strip()
    if c in POG_DIRECT:
        return set(POG_DIRECT[c])
    if c == "CHOL":
        return {"CHOL"} if "Cholangiocarcinoma" in t else None
    if c == "COLO":
        return {"COAD", "READ"} if ("Colorectal" in t and "Neuroendocrine" not in t) else None
    if c == "HNSC":
        return {"HNSC"} if ("Oropharynx" in t or "Nasopharyngeal" in t) else None
    if c == "KDNY":
        return {"KIRC", "KIRP", "KICH"} if "Renal Cell Carcinoma" in t else None
    if c == "LUNG":
        if "Lung Adenocarcinoma" in t:
            return {"LUAD"}
        if "Lung Squamous" in t:
            return {"LUSC"}
        if "Non-Small Cell Lung Cancer" in t:
            return {"LUAD", "LUSC"}
        if "Mesothelioma" in t:
            return {"MESO"}
        return None
    if c == "PANC":
        return {"PAAD"} if t == "Pancreatic Adenocarcinoma" else None
    if c == "STAD":
        return {"STAD"} if "Stomach" in t else None
    if c == "UCEC":
        if "Endometrioid" in t:
            return {"UCEC"}
        if "Carcinosarcoma" in t:
            return {"UCS"}
        return None
    if c == "CNS-PNS":
        if "Glioblastoma" in t:
            return {"GBM"}
        if "Paraganglioma" in t:
            return {"PCPG"}
        return None
    return None


def fast_quantile_to_reference(X: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Vectorised per-row quantile normalisation for complete (NaN-free) matrices.
    Matches `src.external.quantile_to_reference` to float32 precision."""
    X = np.asarray(X, dtype=np.float32)
    n_cols = X.shape[1]
    grid = np.linspace(0.0, 1.0, len(reference), dtype=np.float64)
    out = np.empty_like(X, dtype=np.float32)
    denom = max(n_cols - 1, 1)
    for i in range(X.shape[0]):
        pos = (rankdata(X[i], method="average") - 1.0) / denom
        out[i] = np.interp(pos, grid, reference).astype(np.float32)
    return out


def build_mixed_training(
    Xtr: np.ndarray,
    train_filled: np.ndarray,
    ytr: np.ndarray,
    normals_train: np.ndarray,
    rng: np.random.Generator,
    low: float,
    high: float,
    copies: int,
    ref: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stack original training tumours with `copies` tumour/normal mixture copies.
    If `ref` is provided, each mixed copy is re-normalised to the TCGA reference profile."""
    parts = [Xtr]
    for _ in range(copies):
        Xmix = mixtures(train_filled, normals_train, rng, low, high)
        if ref is not None:
            Xmix = fast_quantile_to_reference(Xmix, ref)
        parts.append(Xmix)
    return np.vstack(parts), np.concatenate([ytr] * (copies + 1))


def make_validation_mixtures(
    va_filled: np.ndarray,
    normals_held: np.ndarray,
    ref: np.ndarray,
    fractions: tuple[float, ...] = VAL_FRACTIONS,
    seed: int = SEED + 1,
) -> dict[float, np.ndarray]:
    """Fixed benchmark of validation tumours blended with held-out GTEx donors and
    quantile-normalised to the TCGA training reference profile."""
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(normals_held), size=len(va_filled))
    paired_normals = normals_held[pick]
    return {a: fast_quantile_to_reference(mix(va_filled, paired_normals, a), ref) for a in fractions}


def score_validation(model, Xva: np.ndarray, yva: np.ndarray, val_mix: dict[float, np.ndarray]) -> dict:
    """Clean validation metrics plus macro-F1 and accuracy at each normalised mixture fraction."""
    clean = evaluate(model, Xva, yva)
    by_frac = {}
    for a, Xm in val_mix.items():
        pred = model.predict(Xm)
        by_frac[str(a)] = {
            "macro_f1": float(f1_score(yva, pred, average="macro")),
            "accuracy": float(accuracy_score(yva, pred)),
        }
    return {
        "clean_macro_f1": float(clean["macro_f1"]),
        "clean_accuracy": float(clean["accuracy"]),
        "mix_mean_macro_f1": float(np.mean([v["macro_f1"] for v in by_frac.values()])),
        "mix_mean_accuracy": float(np.mean([v["accuracy"] for v in by_frac.values()])),
        "by_fraction": by_frac,
    }


def select_best_config(candidates: list[dict], baseline_clean_f1: float, max_clean_drop: float = MAX_CLEAN_DROP) -> dict:
    """Pre-registered rule: highest validation mixture macro-F1 among configs whose clean
    validation macro-F1 does not drop more than `max_clean_drop` below the tumours-only baseline."""
    floor = baseline_clean_f1 - max_clean_drop
    eligible = [c for c in candidates if c["val"]["clean_macro_f1"] >= floor]
    pool = eligible if eligible else candidates
    return max(pool, key=lambda c: c["val"]["mix_mean_macro_f1"])


def load_pog570() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download (if needed) and load the POG570 metastatic RNA-seq cohort (BC Cancer)."""
    EXT.mkdir(parents=True, exist_ok=True)
    for name, (hub, remote, size) in POG_FILES.items():
        fetch(name, remote, size, hub=hub, dest=EXT)

    clin = pd.read_excel(EXT / "Table_S1_Demographics.xlsx")
    clin["PATIENT_ID"] = clin["PATIENT_ID"].astype(str).str.strip()
    clin["ANALYSIS_COHORT"] = clin["ANALYSIS_COHORT"].astype(str).str.strip()
    clin["TUMOUR_TYPE"] = clin["TUMOUR_TYPE"].astype(str).str.strip()
    clin["BIOPSY_COHORT"] = clin["BIOPSY_COHORT"].astype(str).str.strip()
    clin = clin[clin["METASTATIC_OR_RECURRENCE"].astype(str).str.strip() == "Metastatic"].copy()
    clin["allowed"] = [map_pog570_type(c, t) for c, t in zip(clin["ANALYSIS_COHORT"], clin["TUMOUR_TYPE"])]
    total_met = len(clin)
    clin = clin.dropna(subset=["allowed"]).drop_duplicates("PATIENT_ID").copy()
    print(f"  POG570 metastatic tumours: {total_met}, with a clean TCGA counterpart: {len(clin)}")

    wanted = set(clin["PATIENT_ID"])
    expr = pd.read_csv(
        EXT / "POG570_TPM_expression.txt.gz",
        sep="\t",
        index_col=0,
        usecols=["genes", *sorted(wanted)],
        dtype={p: np.float32 for p in wanted},
    )
    # Transform to log2(TPM + 1) before collapsing duplicate Ensembl IDs by mean, matching CPTAC-3.
    expr = np.log2(np.clip(expr, 0.0, None) + 1.0).astype(np.float32)
    probemap = pd.read_csv(EXT / "gencode_v36.probemap", sep="\t")
    expr = collapse_to_symbols(expr, ensembl_to_symbol(expr.index, probemap))
    meta = clin.set_index("PATIENT_ID").loc[expr.index, ["ANALYSIS_COHORT", "TUMOUR_TYPE", "BIOPSY_COHORT", "TUMOUR_CONTENT", "allowed"]]
    return expr, meta


def evaluate_pog570(name: str, model, Xp: np.ndarray, pog_meta: pd.DataFrame) -> tuple[dict, pd.Series, pd.Series, np.ndarray]:
    """Score one model on POG570: overall, by biopsy site, by tumour purity bin, and liver mets called LIHC."""
    proba = model.predict_proba(Xp)
    pred = model.classes_[proba.argmax(axis=1)]
    allowed = pog_meta["allowed"].tolist()
    overall = score(pred, proba, model.classes_, allowed)
    hit = np.array([p in a for p, a in zip(pred, allowed)])
    d = pog_meta.assign(correct=hit, predicted=pred)

    by_site = (
        d.groupby("BIOPSY_COHORT").correct.agg(["mean", "count"])
        .query("count >= 15").round(3).rename(columns={"mean": "accuracy", "count": "n"})
        .reset_index().to_dict("records")
    )
    bins = pd.cut(d["TUMOUR_CONTENT"], bins=[0, 40, 60, 80, 100], labels=["<=40%", "41-60%", "61-80%", "81-100%"])
    by_purity = (
        d.assign(purity_bin=bins).groupby("purity_bin", observed=False).correct.agg(["mean", "count"])
        .round(3).rename(columns={"mean": "accuracy", "count": "n"})
        .reset_index().to_dict("records")
    )
    liver = d["BIOPSY_COHORT"] == "Liver"
    liver_lihc = int(((d["predicted"] == "LIHC") & liver & (d["ANALYSIS_COHORT"] != "HCC")).sum())
    per_cohort = (
        d.groupby("ANALYSIS_COHORT").correct.agg(["sum", "count"])
        .rename(columns={"sum": "correct", "count": "n"}).reset_index().to_dict("records")
    )
    out = {
        "overall": overall,
        "by_biopsy_site": by_site,
        "by_purity": by_purity,
        "liver_called_LIHC": liver_lihc,
        "per_cohort": per_cohort,
    }
    print(f"  POG570 {name:22s} acc {overall['accuracy']:.3f} (top-3 {overall['top3_accuracy']:.3f}) | "
          f"liver acc {d.loc[liver, 'correct'].mean():.3f} | liver mets called LIHC {liver_lihc}")
    return out, d.groupby("BIOPSY_COHORT").correct.mean(), d.assign(purity_bin=bins).groupby("purity_bin", observed=False).correct.mean(), pred


def load_tcga_metastases(genes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Load the 394 held-aside TCGA metastases aligned to `genes`."""
    samples = pd.read_csv(DATA / "samples.csv", dtype=str, keep_default_na=False)
    met = samples[samples.split == "metastasis"]
    tcga = pd.read_pickle(DATA / "expression.pkl")
    return tcga.loc[met["sample"], genes].to_numpy(np.float32), met["cancer_type"].to_numpy()


def evaluate_tcga_metastases(model, X: np.ndarray, y: np.ndarray) -> dict:
    """Score one model on the 394 held-aside TCGA metastases (368 melanoma + 26 other)."""
    proba = model.predict_proba(X)
    pred = model.classes_[proba.argmax(axis=1)]
    overall = score(pred, proba, model.classes_, [{t} for t in y])
    non_skcm = y != "SKCM"
    return {
        "n": int(len(y)),
        "accuracy": overall["accuracy"],
        "top3_accuracy": overall["top3_accuracy"],
        "melanoma_accuracy": float((pred[~non_skcm] == y[~non_skcm]).mean()),
        "other_accuracy": float((pred[non_skcm] == y[non_skcm]).mean()),
        "other_n": int(non_skcm.sum()),
    }


def plot_validation_tuning(grid_records: list[dict], chosen_name: str, baseline_clean: float, path: Path):
    """Scatter/bar summary of validation mixture macro-F1 vs clean macro-F1 across tuning configs."""
    df = pd.DataFrame([
        {
            "name": r["name"],
            "clean_f1": r["val"]["clean_macro_f1"],
            "mix_f1": r["val"]["mix_mean_macro_f1"],
            "renorm": r.get("renorm", False),
            "chosen": r["name"] == chosen_name,
        }
        for r in grid_records
    ]).sort_values("mix_f1", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.35, 1]})
    colors = ["#0a7466" if c else ("#2a6f97" if r else "#9aa5a3") for c, r in zip(df["chosen"], df["renorm"])]
    ax1.barh(df["name"], df["mix_f1"], color=colors)
    ax1.set_xlim(max(0.5, df["mix_f1"].min() - 0.04), min(1.0, df["mix_f1"].max() + 0.02))
    ax1.set_xlabel("Validation normalised-mixture mean macro-F1 (a = 20..75%)")
    ax1.set_title("Validation tuning: mixture recipes (Logistic Regression)")
    ax1.grid(axis="x", alpha=0.3)
    for idx, val in enumerate(df["mix_f1"]):
        ax1.text(val + 0.002, idx, f"{val:.3f}", va="center", fontsize=8)

    for _, row in df.iterrows():
        col = "#0a7466" if row["chosen"] else ("#2a6f97" if row["renorm"] else "#7f8c8d")
        size = 130 if row["chosen"] else 55
        marker = "*" if row["chosen"] else ("s" if row["renorm"] else "o")
        ax2.scatter(row["clean_f1"], row["mix_f1"], color=col, s=size, marker=marker, zorder=3)
    ax2.scatter([], [], color="#7f8c8d", marker="o", s=50, label="Raw mixtures")
    ax2.scatter([], [], color="#2a6f97", marker="s", s=50, label="Re-normalised mixtures")
    ax2.scatter([], [], color="#0a7466", marker="*", s=110, label="Selected on validation")
    ax2.axvline(baseline_clean - MAX_CLEAN_DROP, color="#b8600e", linestyle="--", linewidth=1.2,
                label=f"Clean floor ({baseline_clean - MAX_CLEAN_DROP:.3f})")
    ax2.set_xlabel("Clean validation macro-F1 (a = 0%)")
    ax2.set_ylabel("Normalised-mixture mean macro-F1")
    ax2.set_title("Clean vs mixture trade-off")
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cohort_comparison(models_report: dict, path: Path):
    """Grouped bar chart of accuracy across TCGA test, CPTAC-3, MET500, and POG570 for all 5 models."""
    order = [
        ("logreg_tumours_only", "LogReg base", "#9aa5a3"),
        ("logreg_default_mix", "LogReg default mix", "#64a69c"),
        ("logreg_tuned_mix", "LogReg tuned mix", "#0a7466"),
        ("lgbm_tumours_only", "LightGBM base", "#d89c60"),
        ("lgbm_tuned_mix", "LightGBM tuned mix", "#b8600e"),
    ]
    cohorts = [
        ("TCGA test\n(primary)", lambda r: r["tcga_test"]["accuracy"]),
        ("CPTAC-3\n(primary)", lambda r: r["cptac3"]["accuracy"]),
        ("MET500\n(metastasis)", lambda r: r["met500"]["accuracy"]),
        ("POG570\n(blind metastasis)", lambda r: r["pog570"]["overall"]["accuracy"]),
    ]
    x = np.arange(len(cohorts))
    width = 0.8 / len(order)
    fig, ax = plt.subplots(figsize=(10, 5.1))
    for i, (key, label, color) in enumerate(order):
        vals = [fn(models_report[key]) for _, fn in cohorts]
        bars = ax.bar(x + (i - (len(order) - 1) / 2) * width, vals, width, label=label, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x, [c[0] for c in cohorts], fontsize=9.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Accuracy")
    ax.set_title("Primary tumours vs independent metastases: Logistic Regression and LightGBM", pad=28)
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.11), frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pog570_details(per_site: dict, per_purity: dict, site_rows: list, purity_rows: list, path: Path):
    """Two-panel POG570 breakdown: accuracy by biopsy site (left) and by genomic tumour purity (right)."""
    series = [
        ("logreg_tumours_only", "LogReg base", "#9aa5a3"),
        ("logreg_tuned_mix", "LogReg tuned mix", "#0a7466"),
        ("lgbm_tumours_only", "LightGBM base", "#d89c60"),
        ("lgbm_tuned_mix", "LightGBM tuned mix", "#b8600e"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))

    # Left: biopsy site
    site_order = [r["BIOPSY_COHORT"] for r in site_rows]
    site_n = {r["BIOPSY_COHORT"]: r["n"] for r in site_rows}
    x = np.arange(len(site_order))
    w = 0.8 / len(series)
    for i, (key, label, color) in enumerate(series):
        vals = [per_site[key].get(site, np.nan) for site in site_order]
        ax1.bar(x + (i - (len(series) - 1) / 2) * w, vals, w, label=label, color=color)
    short_labels = [f"{s.replace(' ', chr(10))}\n(n={site_n[s]})" for s in site_order]
    ax1.set_xticks(x, short_labels, fontsize=8)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("POG570 accuracy")
    ax1.set_title("POG570 metastases by biopsy site", pad=24)
    ax1.legend(ncol=2, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.11), frameon=False)
    ax1.grid(axis="y", alpha=0.3)

    # Right: tumour purity bins
    bin_order = [str(r["purity_bin"]) for r in purity_rows]
    bin_n = {str(r["purity_bin"]): r["n"] for r in purity_rows}
    xp = np.arange(len(bin_order))
    for key, label, color in series:
        vals = [per_purity[key].get(b, np.nan) for b in bin_order]
        ax2.plot(xp, vals, marker="o", linewidth=2.2, color=color, label=label)
    ax2.set_xticks(xp, [f"{b}\n(n={bin_n[b]})" for b in bin_order], fontsize=8.5)
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("Tumour purity (TUMOUR_CONTENT)")
    ax2.set_ylabel("POG570 accuracy")
    ax2.set_title("POG570 accuracy vs real biopsy tumour purity", pad=24)
    ax2.legend(ncol=2, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.11), frameon=False)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def replot_from_json(path: Path = RESULTS / "tune_mixtures.json") -> None:
    """Regenerate all three stage-9 figures from the saved JSON report."""
    report = json.loads(path.read_text())
    plot_validation_tuning(
        report["validation"]["logreg_grid"],
        report["design"]["chosen_config"]["name"],
        report["validation"]["logreg_tumours_only"]["clean_macro_f1"],
        RESULTS / "figures" / "tune_validation_grid.png",
    )
    plot_cohort_comparison(report["models"], RESULTS / "figures" / "external_metastases_comparison.png")
    per_site = {
        k: {r["BIOPSY_COHORT"]: r["accuracy"] for r in v["pog570"]["by_biopsy_site"]}
        for k, v in report["models"].items()
    }
    per_purity = {
        k: {str(r["purity_bin"]): r["accuracy"] for r in v["pog570"]["by_purity"]}
        for k, v in report["models"].items()
    }
    plot_pog570_details(
        per_site,
        per_purity,
        report["models"]["logreg_tumours_only"]["pog570"]["by_biopsy_site"],
        report["models"]["logreg_tumours_only"]["pog570"]["by_purity"],
        RESULTS / "figures" / "pog570_by_site_and_purity.png",
    )


def main() -> int:
    t0 = time.time()
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    s = load_setup()
    normals_train, normals_held = s.Xg[~s.g_test], s.Xg[s.g_test]
    va_filled = np.where(np.isnan(s.Xva), np.nanmedian(s.Xtr, axis=0), s.Xva)
    ref = reference_profile(s.train_filled)
    val_mix = make_validation_mixtures(va_filled, normals_held, ref, VAL_FRACTIONS, seed=SEED + 1)

    print("\n=== Stage 1: Validation tuning (zero test/external data) ===")
    base_lr = logistic_pipeline(k=5000, C=0.1).fit(s.Xtr, s.ytr)
    base_val = score_validation(base_lr, s.Xva, s.yva, val_mix)
    print(f"  baseline LogReg C=0.1 | clean F1 {base_val['clean_macro_f1']:.4f} | norm-mix F1 {base_val['mix_mean_macro_f1']:.4f}")

    tuning_records = []
    # Stage 1a: upper bound x copies x renorm at baseline C=0.1
    stage1a = [
        (high, copies, renorm)
        for high in (0.6, 0.75, 0.85)
        for copies in (1, 2)
        for renorm in (False, True)
    ]
    for idx, (high, copies, renorm) in enumerate(stage1a):
        name = f"u={high:.2f}_c={copies}_{'rn' if renorm else 'raw'}_C=0.1"
        ts = time.time()
        X_aug, y_aug = build_mixed_training(
            s.Xtr, s.train_filled, s.ytr, normals_train,
            np.random.default_rng(SEED), 0.1, high, copies, ref=ref if renorm else None,
        )
        m = logistic_pipeline(k=5000, C=0.1).fit(X_aug, y_aug)
        v = score_validation(m, s.Xva, s.yva, val_mix)
        rec = {"name": name, "low": 0.1, "high": high, "copies": copies, "renorm": renorm, "C": 0.1, "val": v}
        tuning_records.append(rec)
        print(f"  [{idx + 1:2d}/{len(stage1a)}] {name:26s} clean F1 {v['clean_macro_f1']:.4f} | "
              f"norm-mix F1 {v['mix_mean_macro_f1']:.4f} ({time.time() - ts:.0f}s)")
        del X_aug, y_aug, m
        gc.collect()

    best_1a = select_best_config(tuning_records, base_val["clean_macro_f1"])
    print(f"  -> best after stage 1a: {best_1a['name']} (mix F1 {best_1a['val']['mix_mean_macro_f1']:.4f})")

    # Stage 1b: check copies=3 for the best (high, renorm) and C in (0.01, 1.0) for the best recipe
    extra_specs = [(best_1a["high"], 3, best_1a["renorm"], 0.1)]
    for high, copies, renorm, C in extra_specs:
        name = f"u={high:.2f}_c={copies}_{'rn' if renorm else 'raw'}_C={C}"
        ts = time.time()
        X_aug, y_aug = build_mixed_training(
            s.Xtr, s.train_filled, s.ytr, normals_train,
            np.random.default_rng(SEED), 0.1, high, copies, ref=ref if renorm else None,
        )
        m = logistic_pipeline(k=5000, C=C).fit(X_aug, y_aug)
        v = score_validation(m, s.Xva, s.yva, val_mix)
        tuning_records.append({"name": name, "low": 0.1, "high": high, "copies": copies, "renorm": renorm, "C": C, "val": v})
        print(f"  [extra] {name:26s} clean F1 {v['clean_macro_f1']:.4f} | "
              f"norm-mix F1 {v['mix_mean_macro_f1']:.4f} ({time.time() - ts:.0f}s)")
        del X_aug, y_aug, m
        gc.collect()

    best_recipe = select_best_config(tuning_records, base_val["clean_macro_f1"])
    for C in (0.01, 1.0):
        name = f"u={best_recipe['high']:.2f}_c={best_recipe['copies']}_{'rn' if best_recipe['renorm'] else 'raw'}_C={C}"
        ts = time.time()
        X_aug, y_aug = build_mixed_training(
            s.Xtr, s.train_filled, s.ytr, normals_train,
            np.random.default_rng(SEED), 0.1, best_recipe["high"], best_recipe["copies"],
            ref=ref if best_recipe["renorm"] else None,
        )
        m = logistic_pipeline(k=5000, C=C).fit(X_aug, y_aug)
        v = score_validation(m, s.Xva, s.yva, val_mix)
        tuning_records.append({
            "name": name, "low": 0.1, "high": best_recipe["high"], "copies": best_recipe["copies"],
            "renorm": best_recipe["renorm"], "C": C, "val": v,
        })
        print(f"  [C-chk] {name:26s} clean F1 {v['clean_macro_f1']:.4f} | "
              f"norm-mix F1 {v['mix_mean_macro_f1']:.4f} ({time.time() - ts:.0f}s)")
        del X_aug, y_aug, m
        gc.collect()

    chosen = select_best_config(tuning_records, base_val["clean_macro_f1"])
    print(f"\n  CHOSEN ON VALIDATION: {chosen['name']} "
          f"(clean F1 {chosen['val']['clean_macro_f1']:.4f}, norm-mix F1 {chosen['val']['mix_mean_macro_f1']:.4f})")

    plot_validation_tuning(tuning_records, chosen["name"], base_val["clean_macro_f1"],
                           RESULTS / "figures" / "tune_validation_grid.png")

    print("\n=== Stage 2: Fit final 5 models (Logistic Regression + LightGBM) ===")
    # 1. LogReg baseline (already fitted: base_lr)
    # 2. LogReg untuned default mixtures (stage 8 baseline)
    X_def, y_def = build_mixed_training(s.Xtr, s.train_filled, s.ytr, normals_train, np.random.default_rng(SEED), 0.1, 0.6, 1, ref=None)
    lr_def = logistic_pipeline(k=5000, C=0.1).fit(X_def, y_def)
    del X_def, y_def
    gc.collect()

    # 3. LogReg validation-tuned mixtures
    X_tuned, y_tuned = build_mixed_training(
        s.Xtr, s.train_filled, s.ytr, normals_train,
        np.random.default_rng(SEED), chosen["low"], chosen["high"], chosen["copies"],
        ref=ref if chosen["renorm"] else None,
    )
    ts = time.time()
    lr_tuned = logistic_pipeline(k=5000, C=chosen["C"]).fit(X_tuned, y_tuned)
    print(f"  fitted logreg_tuned_mix in {time.time() - ts:.0f}s")

    # 4. LightGBM tumours only
    ts = time.time()
    lgbm_base = lightgbm_pipeline(k=2000).fit(s.Xtr, s.ytr)
    lgbm_base_val = score_validation(lgbm_base, s.Xva, s.yva, val_mix)
    print(f"  fitted lgbm_tumours_only in {time.time() - ts:.0f}s | clean F1 {lgbm_base_val['clean_macro_f1']:.4f} | "
          f"norm-mix F1 {lgbm_base_val['mix_mean_macro_f1']:.4f}")

    # 5. LightGBM + validation-tuned mixtures (same augmented data as lr_tuned)
    ts = time.time()
    lgbm_tuned = lightgbm_pipeline(k=2000).fit(X_tuned, y_tuned)
    lgbm_tuned_val = score_validation(lgbm_tuned, s.Xva, s.yva, val_mix)
    print(f"  fitted lgbm_tuned_mix in {time.time() - ts:.0f}s | clean F1 {lgbm_tuned_val['clean_macro_f1']:.4f} | "
          f"norm-mix F1 {lgbm_tuned_val['mix_mean_macro_f1']:.4f}")
    del X_tuned, y_tuned
    gc.collect()

    print("\n=== Stage 3: Single blind evaluation on TCGA test, TCGA mets, CPTAC-3, MET500, and POG570 ===")
    e = load_external(s)
    pog_expr, pog_meta = load_pog570()
    Xp = align(pog_expr, s.genes)
    sh_p = ~np.isnan(Xp).all(axis=0)
    Xp[:, sh_p] = quantile_to_reference(Xp[:, sh_p], reference_profile(s.train_filled[:, sh_p]))
    pog_genes_present = int(sh_p.sum())
    print(f"  POG570 aligned: {len(pog_meta)} samples, {pog_genes_present} of {len(s.genes)} shared genes present")

    models = {
        "logreg_tumours_only": base_lr,
        "logreg_default_mix": lr_def,
        "logreg_tuned_mix": lr_tuned,
        "lgbm_tumours_only": lgbm_base,
        "lgbm_tuned_mix": lgbm_tuned,
    }

    report = {
        "design": {
            "val_fractions": list(VAL_FRACTIONS),
            "val_mixtures_normalised": True,
            "max_clean_drop": MAX_CLEAN_DROP,
            "chosen_config": {k: chosen[k] for k in ("name", "low", "high", "copies", "renorm", "C")},
        },
        "validation": {
            "logreg_tumours_only": base_val,
            "logreg_grid": tuning_records,
            "lgbm_tumours_only": lgbm_base_val,
            "lgbm_tuned_mix": lgbm_tuned_val,
        },
        "pog570_info": {
            "n_samples": int(len(pog_meta)),
            "shared_genes_present": pog_genes_present,
            "shared_genes_total": int(len(s.genes)),
            "cohorts": int(pog_meta["ANALYSIS_COHORT"].nunique()),
            "liver_biopsies": int((pog_meta["BIOPSY_COHORT"] == "Liver").sum()),
        },
        "models": {},
        "paired_tests": {},
    }

    pog_site_series = {}
    pog_purity_series = {}
    met_preds = {}
    pog_preds = {}

    X_tcga_met, y_tcga_met = load_tcga_metastases(s.genes)
    for name, model in models.items():
        r, _ = evaluate_all(name, model, s, e)
        r["tcga_metastases"] = evaluate_tcga_metastases(model, X_tcga_met, y_tcga_met)
        r["pog570"], pog_site_series[name], pog_purity_series[name], pog_preds[name] = evaluate_pog570(name, model, Xp, pog_meta)
        met_preds[name] = model.predict(e.Xm)
        report["models"][name] = r

    pog_allowed = pog_meta["allowed"].tolist()
    pairs = [
        ("logreg_base_vs_tuned", "logreg_tumours_only", "logreg_tuned_mix"),
        ("logreg_default_vs_tuned", "logreg_default_mix", "logreg_tuned_mix"),
        ("lgbm_base_vs_tuned", "lgbm_tumours_only", "lgbm_tuned_mix"),
        ("logreg_tuned_vs_lgbm_tuned", "logreg_tuned_mix", "lgbm_tuned_mix"),
    ]
    for label, a, b in pairs:
        report["paired_tests"][label] = {
            "met500": paired_test(met_preds[a], met_preds[b], e.allowed),
            "pog570": paired_test(pog_preds[a], pog_preds[b], pog_allowed),
        }
        print(f"  paired {label:28s} | MET500 p={report['paired_tests'][label]['met500']['p_value']:.4f} "
              f"({report['paired_tests'][label]['met500']['only_first_correct']} vs {report['paired_tests'][label]['met500']['only_second_correct']}) | "
              f"POG570 p={report['paired_tests'][label]['pog570']['p_value']:.4f} "
              f"({report['paired_tests'][label]['pog570']['only_first_correct']} vs {report['paired_tests'][label]['pog570']['only_second_correct']})")

    plot_cohort_comparison(report["models"], RESULTS / "figures" / "external_metastases_comparison.png")
    plot_pog570_details(
        pog_site_series,
        pog_purity_series,
        report["models"]["logreg_tumours_only"]["pog570"]["by_biopsy_site"],
        report["models"]["logreg_tumours_only"]["pog570"]["by_purity"],
        RESULTS / "figures" / "pog570_by_site_and_purity.png",
    )

    out_path = RESULTS / "tune_mixtures.json"
    out_path.write_text(json.dumps(report, indent=2, default=float))
    print(f"\nSaved {out_path} and figures in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    if "--replot" in sys.argv[1:]:
        replot_from_json()
        print("replotted figures from tune_mixtures.json")
        sys.exit(0)
    sys.exit(main())
