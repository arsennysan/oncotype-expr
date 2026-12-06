"""Stage 12: Pan-cancer tumour purity regression & tumour-vs-normal detection trained ONLY on
synthetic TCGA + GTEx mixtures (zero real purity labels in training).

Design (fixed before touching POG570 or MET500 purity labels):
1. Training data:
   - TCGA training primary tumours (target purity = 1.0);
   - Synthetic mixtures of TCGA training tumours + GTEx training donors at normal share
     a ~ U(0.05, 0.95), re-normalised to the TCGA reference profile (target purity = 1 - a);
   - Pure GTEx training normal tissues (target purity = 0.0).
2. Validation (no external data touched):
   - Held-out synthetic mixtures (TCGA val + held-out GTEx donors) to pick Ridge `alpha`;
   - Also fit `LGBMRegressor` on the exact same training data.
3. Blind external evaluation:
   - Real genomic tumour purity in POG570 (`TUMOUR_CONTENT / 100`, n=380) and MET500 (`tc`, n=437);
   - Tumour-vs-normal separation (TCGA test vs held-out GTEx donors, AUROC);
   - Sanity check on pure cancer cell lines (CCLE, n=827).

    python -m src.purity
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
from scipy.stats import pearsonr, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.background import load_external, load_setup
from src.external import align, quantile_to_reference, reference_profile
from src.extra_cohorts import load_ccle
from src.mixtures import mix
from src.models import SEED, TopVarianceGenes
from src.tune_mixtures import fast_quantile_to_reference, load_pog570

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def ridge_purity_pipeline(k: int = 5000, alpha: float = 1000.0) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("genes", TopVarianceGenes(k)),
        ("scale", StandardScaler()),
        ("reg", Ridge(alpha=alpha)),
    ])


def lgbm_purity_pipeline(k: int = 2000, **params) -> Pipeline:
    from lightgbm import LGBMRegressor

    defaults = dict(
        n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.3, random_state=SEED, n_jobs=-1, verbose=-1,
    )
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("genes", TopVarianceGenes(k)),
        ("reg", LGBMRegressor(**(defaults | params))),
    ])


def build_purity_dataset(
    X_tumour: np.ndarray,
    tumour_filled: np.ndarray,
    normals: np.ndarray,
    ref: np.ndarray,
    rng: np.random.Generator,
    copies: int = 2,
    low: float = 0.05,
    high: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct `(X, y_purity)` from pure tumours (1.0), re-normalised mixtures (1 - a), and pure normals (0.0)."""
    X_parts = [X_tumour]
    y_parts = [np.ones(len(X_tumour), dtype=np.float32)]
    for _ in range(copies):
        pick = rng.integers(0, len(normals), size=len(tumour_filled))
        a = rng.uniform(low, high, size=len(tumour_filled)).astype(np.float32)
        X_mix = fast_quantile_to_reference(mix(tumour_filled, normals[pick], a), ref)
        X_parts.append(X_mix)
        y_parts.append((1.0 - a).astype(np.float32))
    X_parts.append(normals)
    y_parts.append(np.zeros(len(normals), dtype=np.float32))
    return np.vstack(X_parts), np.concatenate(y_parts)


def purity_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Clip predictions to [0, 1] and compute Pearson r, Spearman rho, MAE, RMSE."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, 1.0)
    r, pr = pearsonr(yt, yp)
    rho, prho = spearmanr(yt, yp)
    return {
        "n": int(len(yt)),
        "pearson_r": float(r),
        "pearson_p": float(pr),
        "spearman_rho": float(rho),
        "spearman_p": float(prho),
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(root_mean_squared_error(yt, yp)),
        "mean_true": float(yt.mean()),
        "mean_pred": float(yp.mean()),
    }


def top_purity_genes(ridge_pipe: Pipeline, genes: np.ndarray, n: int = 10) -> dict:
    """Top positive (tumour-associated) and negative (normal/stroma-associated) Ridge weights."""
    sel = genes[ridge_pipe.named_steps["genes"].selected_]
    coef = ridge_pipe.named_steps["reg"].coef_
    pos = np.argsort(coef)[::-1][:n]
    neg = np.argsort(coef)[:n]
    return {
        "positive_tumour": [{"gene": str(sel[i]), "weight": float(coef[i])} for i in pos],
        "negative_normal": [{"gene": str(sel[i]), "weight": float(coef[i])} for i in neg],
    }


def plot_blind_purity(pog_true, pog_pred, met_true, met_pred, pog_m: dict, met_m: dict, model_label: str, path: Path):
    """Two-panel scatter of predicted purity vs real genomic purity on POG570 and MET500."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    for ax, yt, yp, m, title, col in (
        (ax1, pog_true, pog_pred, pog_m, f"POG570 metastases (n={pog_m['n']})", "#0a7466"),
        (ax2, met_true, met_pred, met_m, f"MET500 metastases (n={met_m['n']})", "#2a6f97"),
    ):
        yp_c = np.clip(yp, 0.0, 1.0)
        ax.scatter(yt * 100, yp_c * 100, alpha=0.45, s=22, color=col, edgecolors="none")
        ax.plot([0, 100], [0, 100], "--", color="#888888", linewidth=1, label="y = x")
        slope, intercept = np.polyfit(yt * 100, yp_c * 100, 1)
        xs = np.linspace(10, 100, 50)
        ax.plot(xs, np.clip(slope * xs + intercept, 0, 100), color="#b8600e", linewidth=2, label="Linear fit")
        ax.set_xlim(0, 103)
        ax.set_ylim(0, 103)
        ax.set_xlabel("Real genomic tumour purity (%)")
        ax.set_ylabel("Predicted tumour purity (%)")
        ax.set_title(f"{title}\nSpearman ρ = {m['spearman_rho']:.3f}, Pearson r = {m['pearson_r']:.3f}, MAE = {m['mae']*100:.1f}%")
        ax.legend(fontsize=8.5, loc="upper left")
        ax.grid(alpha=0.25)
    fig.suptitle(f"Blind tumour purity prediction ({model_label} — trained on synthetic mixtures only)", y=1.02, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_distributions_and_genes(dists: dict, genes_info: dict, path: Path):
    """Left: predicted purity distribution from GTEx normals to CCLE cell lines. Right: top Ridge purity genes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    order = [
        ("GTEx held-out\n(normals)", "gtex_heldout", "#7f8c8d"),
        ("MET500\n(metastases)", "met500", "#2a6f97"),
        ("POG570\n(metastases)", "pog570", "#0a7466"),
        ("TCGA test\n(primary)", "tcga_test", "#4d8b82"),
        ("CCLE\n(cell lines)", "ccle", "#b8600e"),
    ]
    data = [np.clip(dists[k], 0, 1) * 100 for _, k, _ in order]
    bp = ax1.boxplot(data, tick_labels=[lbl for lbl, _, _ in order], patch_artist=True, showfliers=False)
    for patch, (_, _, col) in zip(bp["boxes"], order):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for median in bp["medians"]:
        median.set_color("#111111")
        median.set_linewidth(1.8)
    ax1.set_ylim(-3, 105)
    ax1.set_ylabel("Predicted tumour purity (%)")
    ax1.set_title("Predicted purity spectrum: normals → metastases → primary → cell lines")
    ax1.grid(axis="y", alpha=0.3)

    pos = genes_info["positive_tumour"][:8]
    neg = genes_info["negative_normal"][:8][::-1]
    both = neg + pos[::-1]
    labels = [r["gene"] for r in both]
    weights = [r["weight"] for r in both]
    cols = ["#7f8c8d" if w < 0 else "#0a7466" for w in weights]
    ax2.barh(labels, weights, color=cols)
    ax2.axvline(0, color="#333333", linewidth=0.9)
    ax2.set_xlabel("Standardised Ridge weight (+ tumour / - normal)")
    ax2.set_title("Top genes driving predicted tumour purity")
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    t0 = time.time()
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    s = load_setup()
    normals_train, normals_held = s.Xg[~s.g_test], s.Xg[s.g_test]
    va_filled = np.where(np.isnan(s.Xva), np.nanmedian(s.Xtr, axis=0), s.Xva)
    ref = reference_profile(s.train_filled)

    print("Building synthetic purity training & validation sets...")
    X_tr, y_tr = build_purity_dataset(s.train_filled, s.train_filled, normals_train, ref, np.random.default_rng(SEED), copies=2)
    X_va, y_va = build_purity_dataset(va_filled, va_filled, normals_held, ref, np.random.default_rng(SEED + 10), copies=1)

    print("=== Step 1: Validation tuning for Ridge + fitting LightGBM regressor ===")
    # Fit preprocessing once (avoid redundant 2.7 GB median-argsort allocations across alphas).
    pre = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("genes", TopVarianceGenes(5000)),
        ("scale", StandardScaler()),
    ]).fit(X_tr, y_tr)
    X_tr_s = pre.transform(X_tr)
    X_va_s = pre.transform(X_va)

    best_alpha, best_reg, best_va = None, None, None
    ridge_grid = []
    for alpha in (10.0, 100.0, 1000.0, 5000.0):
        reg = Ridge(alpha=alpha).fit(X_tr_s, y_tr)
        vm = purity_metrics(y_va, reg.predict(X_va_s))
        ridge_grid.append({"alpha": alpha, **vm})
        print(f"  Ridge alpha={alpha:6.1f} | val rho {vm['spearman_rho']:.4f} | r {vm['pearson_r']:.4f} | MAE {vm['mae']:.4f}")
        if best_va is None or vm["mae"] < best_va["mae"]:
            best_alpha, best_reg, best_va = alpha, reg, vm

    best_ridge = Pipeline([*pre.steps, ("reg", best_reg)])
    del X_tr_s, X_va_s
    gc.collect()

    ts = time.time()
    lgbm_reg = lgbm_purity_pipeline(k=2000).fit(X_tr, y_tr)
    lgbm_va = purity_metrics(y_va, lgbm_reg.predict(X_va))
    print(f"  LGBMRegressor ({time.time() - ts:.0f}s) | val rho {lgbm_va['spearman_rho']:.4f} | r {lgbm_va['pearson_r']:.4f} | MAE {lgbm_va['mae']:.4f}")
    del X_tr, y_tr, X_va, y_va
    gc.collect()

    print("\n=== Step 2: Blind external evaluation (POG570, MET500, GTEx vs TCGA, CCLE) ===")
    e = load_external(s)
    pog_expr, pog_meta = load_pog570()
    Xp = align(pog_expr, s.genes)
    sh_p = ~np.isnan(Xp).all(axis=0)
    Xp[:, sh_p] = quantile_to_reference(Xp[:, sh_p], reference_profile(s.train_filled[:, sh_p]))

    ccle_expr, _ = load_ccle()
    X_ccle = align(ccle_expr, s.genes)
    sh_c = ~np.isnan(X_ccle).all(axis=0)
    X_ccle[:, sh_c] = quantile_to_reference(X_ccle[:, sh_c], reference_profile(s.train_filled[:, sh_c]))

    pog_true = pog_meta["TUMOUR_CONTENT"].to_numpy(dtype=np.float64) / 100.0
    met_true = e.met_meta["tc"].to_numpy(dtype=np.float64)

    models = {"ridge": best_ridge, "lightgbm": lgbm_reg}
    report = {
        "design": {
            "training_sources": "TCGA train (1.0) + 2x re-normalised TCGA+GTEx mixtures (a~U[0.05,0.95]) + GTEx train (0.0)",
            "real_purity_labels_in_training": 0,
            "chosen_ridge_alpha": best_alpha,
        },
        "validation": {"ridge_grid": ridge_grid, "lightgbm": lgbm_va},
        "models": {},
        "top_ridge_genes": top_purity_genes(best_ridge, s.genes, n=12),
    }

    preds_store = {}
    for mname, model in models.items():
        p_pog = model.predict(Xp)
        p_met = model.predict(e.Xm)
        p_tcga = model.predict(s.Xte)
        p_gtex = model.predict(normals_held)
        p_ccle = model.predict(X_ccle)
        preds_store[mname] = {"pog570": p_pog, "met500": p_met, "tcga_test": p_tcga, "gtex_heldout": p_gtex, "ccle": p_ccle}

        tvn_y = np.concatenate([np.ones(len(p_tcga)), np.zeros(len(p_gtex))])
        tvn_s = np.concatenate([p_tcga, p_gtex])
        tvn_auroc = float(roc_auc_score(tvn_y, tvn_s))

        entry = {
            "pog570": purity_metrics(pog_true, p_pog),
            "met500": purity_metrics(met_true, p_met),
            "tumour_vs_normal_auroc": tvn_auroc,
            "median_pred": {
                "gtex_heldout": float(np.median(np.clip(p_gtex, 0, 1))),
                "met500": float(np.median(np.clip(p_met, 0, 1))),
                "pog570": float(np.median(np.clip(p_pog, 0, 1))),
                "tcga_test": float(np.median(np.clip(p_tcga, 0, 1))),
                "ccle": float(np.median(np.clip(p_ccle, 0, 1))),
            },
        }
        report["models"][mname] = entry
        print(
            f"  {mname:10s} | POG570 rho={entry['pog570']['spearman_rho']:.3f} r={entry['pog570']['pearson_r']:.3f} MAE={entry['pog570']['mae']:.3f} | "
            f"MET500 rho={entry['met500']['spearman_rho']:.3f} r={entry['met500']['pearson_r']:.3f} MAE={entry['met500']['mae']:.3f} | "
            f"TvN AUROC={tvn_auroc:.4f} | medians GTEx={entry['median_pred']['gtex_heldout']:.2f} CCLE={entry['median_pred']['ccle']:.2f}"
        )

    # Pick the validation winner for the main figures (lowest val MAE)
    best_name = "lightgbm" if lgbm_va["mae"] < best_va["mae"] else "ridge"
    report["design"]["validation_winner"] = best_name
    plot_blind_purity(
        pog_true, preds_store[best_name]["pog570"],
        met_true, preds_store[best_name]["met500"],
        report["models"][best_name]["pog570"],
        report["models"][best_name]["met500"],
        f"{best_name.upper()} (val winner)",
        RESULTS / "figures" / "purity_blind_validation.png",
    )
    plot_distributions_and_genes(
        preds_store[best_name],
        report["top_ridge_genes"],
        RESULTS / "figures" / "purity_distributions_and_genes.png",
    )

    out_path = RESULTS / "purity.json"
    out_path.write_text(json.dumps(report, indent=2, default=float))
    print(f"\nSaved {out_path} and figures in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
