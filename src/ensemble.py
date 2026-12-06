"""Stage 10: Ensemble of LogReg + LightGBM (both trained on validation-tuned mixtures),
probability calibration (temperature scaling), and selective prediction (abstention).

Pre-registered design (zero leakage onto test or external cohorts):
1. Both models (`logreg_tuned_mix`, `lgbm_tuned_mix`) use the Stage 9 validation-winning
   mixture recipe (`a ~ U(0.1, 0.85)`, 3 re-normalised copies, LogReg C=0.01).
2. Ensemble weight `w` in `p = w * p_logreg + (1 - w) * p_lgbm` and temperature `T` for
   probability calibration are fitted strictly on the TCGA validation set + held-out GTEx
   normalised mixtures by minimising negative log-likelihood (log-loss).
3. Single evaluation on TCGA test, TCGA metastases, CPTAC-3, MET500, and POG570:
   - accuracy, top-3 accuracy, liver accuracy, liver mets called LIHC, paired McNemar tests;
   - top-1 confidence calibration (ECE, Brier score, reliability diagram) before/after T-scaling;
   - selective prediction (accuracy vs coverage curve, error-detection AUROC, fixed thresholds).

    python -m src.ensemble
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss, roc_auc_score

from src.background import load_external, load_setup
from src.external import align, quantile_to_reference, reference_profile, score
from src.mixtures import paired_test
from src.models import SEED, lightgbm_pipeline, logistic_pipeline
from src.tune_mixtures import (
    VAL_FRACTIONS,
    build_mixed_training,
    load_pog570,
    load_tcga_metastases,
    make_validation_mixtures,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

BLEND_WEIGHTS = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0)
COVERAGES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
THRESHOLDS = (0.5, 0.7, 0.8, 0.9)
EPS = 1e-12


def blend_proba(p_a: np.ndarray, p_b: np.ndarray, w: float) -> np.ndarray:
    """Convex combination of two probability matrices aligned on the same class order."""
    p = w * np.asarray(p_a, dtype=np.float64) + (1.0 - w) * np.asarray(p_b, dtype=np.float64)
    p = np.clip(p, EPS, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def temperature_scale(proba: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling to predicted probabilities: softmax(log(p) / T).
    Strictly preserves argmax and confidence ranking while calibrating probability magnitudes."""
    logits = np.log(np.clip(np.asarray(proba, dtype=np.float64), EPS, 1.0)) / float(temperature)
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def fit_temperature(proba: np.ndarray, y_true: np.ndarray, classes: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimising multi-class log-loss on validation data."""
    idx_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([idx_map[y] for y in y_true])
    log_p = np.log(np.clip(np.asarray(proba, dtype=np.float64), EPS, 1.0))

    def nll(T: float) -> float:
        scaled = log_p / T
        scaled -= scaled.max(axis=1, keepdims=True)
        lse = np.log(np.exp(scaled).sum(axis=1))
        return float(-np.mean(scaled[np.arange(len(y_idx)), y_idx] - lse))

    res = minimize_scalar(nll, bounds=(0.15, 5.0), method="bounded")
    return float(res.x)


def select_blend_weight(
    p_a: np.ndarray,
    p_b: np.ndarray,
    y_true: np.ndarray,
    classes: np.ndarray,
    weights: tuple[float, ...] = BLEND_WEIGHTS,
) -> tuple[float, list[dict]]:
    """Choose the ensemble weight `w` minimising log-loss on validation data."""
    rows = []
    for w in weights:
        p = blend_proba(p_a, p_b, w)
        pred = classes[p.argmax(axis=1)]
        rows.append({
            "w_logreg": float(w),
            "log_loss": float(log_loss(y_true, p, labels=classes)),
            "accuracy": float((pred == y_true).mean()),
        })
    best = min(rows, key=lambda r: r["log_loss"])
    return float(best["w_logreg"]), rows


def calibration_stats(proba: np.ndarray, classes: np.ndarray, allowed: list[set], n_bins: int = 10) -> dict:
    """Top-1 confidence calibration: ECE, Brier score, mean confidence, and reliability bins."""
    conf = proba.max(axis=1)
    pred = classes[proba.argmax(axis=1)]
    correct = np.array([p in a for p, a in zip(pred, allowed)], dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    n = len(correct)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        cnt = int(mask.sum())
        if cnt:
            acc_b = float(correct[mask].mean())
            conf_b = float(conf[mask].mean())
            ece += (cnt / n) * abs(acc_b - conf_b)
            bins.append({"bin_low": float(lo), "bin_high": float(hi), "n": cnt, "confidence": conf_b, "accuracy": acc_b})
    return {
        "n": int(n),
        "accuracy": float(correct.mean()),
        "mean_confidence": float(conf.mean()),
        "ece": float(ece),
        "brier": float(np.mean((conf - correct) ** 2)),
        "bins": bins,
    }


def selective_stats(
    proba: np.ndarray,
    classes: np.ndarray,
    allowed: list[set],
    coverages: tuple[float, ...] = COVERAGES,
    thresholds: tuple[float, ...] = THRESHOLDS,
) -> dict:
    """Selective prediction (abstention): error-detection AUROC, accuracy at fixed coverages,
    and accuracy/coverage at fixed confidence thresholds."""
    conf = proba.max(axis=1)
    pred = classes[proba.argmax(axis=1)]
    correct = np.array([p in a for p, a in zip(pred, allowed)], dtype=np.int32)
    auroc = float(roc_auc_score(correct, conf)) if 0 < correct.sum() < len(correct) else float("nan")

    order = np.argsort(conf)[::-1]
    by_coverage = []
    for cov in coverages:
        k = max(1, int(round(cov * len(correct))))
        idx = order[:k]
        by_coverage.append({
            "coverage": float(k / len(correct)),
            "n_answered": int(k),
            "accuracy": float(correct[idx].mean()),
            "min_confidence": float(conf[idx[-1]]),
        })

    by_threshold = []
    for th in thresholds:
        mask = conf >= th
        cnt = int(mask.sum())
        by_threshold.append({
            "threshold": float(th),
            "coverage": float(cnt / len(correct)),
            "n_answered": cnt,
            "accuracy": float(correct[mask].mean()) if cnt else float("nan"),
        })

    return {"error_detection_auroc": auroc, "by_coverage": by_coverage, "by_threshold": by_threshold}


def score_proba_cohort(proba: np.ndarray, classes: np.ndarray, allowed: list[set]) -> dict:
    pred = classes[proba.argmax(axis=1)]
    return score(pred, proba, classes, allowed)


def plot_ensemble_comparison(report: dict, path: Path):
    """Two-panel figure: validation blend curve (left) and accuracy across all 4 cohorts (right)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1, 1.45]})

    curve = pd.DataFrame(report["validation"]["blend_curve"])
    ax1.plot(curve["w_logreg"], curve["log_loss"], marker="o", linewidth=2.2, color="#0a7466")
    w_star = report["design"]["w_logreg"]
    ll_star = curve.loc[curve["w_logreg"] == w_star, "log_loss"].iloc[0]
    ax1.scatter([w_star], [ll_star], color="#b8600e", s=110, marker="*", zorder=4, label=f"Selected w = {w_star:.1f}")
    ax1.set_xlabel("LogReg weight w  (0 = LightGBM only, 1 = LogReg only)")
    ax1.set_ylabel("Validation mixture log-loss (lower is better)")
    ax1.set_title("Validation ensemble weight selection")
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.3)

    series = [
        ("logreg_tuned_mix", "LogReg tuned mix", "#0a7466"),
        ("lgbm_tuned_mix", "LightGBM tuned mix", "#b8600e"),
        ("ensemble", f"Ensemble (w={w_star:.1f})", "#2a6f97"),
    ]
    cohorts = [
        ("TCGA test", "tcga_test"),
        ("CPTAC-3", "cptac3"),
        ("MET500", "met500"),
        ("POG570\n(blind)", "pog570"),
    ]
    x = np.arange(len(cohorts))
    width = 0.8 / len(series)
    for i, (key, label, color) in enumerate(series):
        vals = [report["cohorts"][ck][key]["accuracy"] for _, ck in cohorts]
        bars = ax2.bar(x + (i - (len(series) - 1) / 2) * width, vals, width, label=label, color=color)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x, [c[0] for c in cohorts], fontsize=9.5)
    ax2.set_ylim(0, 1.09)
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Single models vs Ensemble across cohorts", pad=22)
    ax2.legend(ncol=3, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 1.10), frameon=False)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_selective_and_calibration(report: dict, path: Path):
    """Two-panel clinical figure on MET500 & POG570: accuracy vs coverage (left) and reliability diagram (right)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7))

    # Left: accuracy vs coverage on MET500 and POG570
    for ck, label, color, ls in (
        ("pog570", "POG570 — Ensemble", "#0a7466", "-"),
        ("met500", "MET500 — Ensemble", "#2a6f97", "-"),
    ):
        sel = report["cohorts"][ck]["ensemble_selective"]["by_coverage"]
        cov = [r["coverage"] * 100 for r in sel]
        acc = [r["accuracy"] for r in sel]
        auc = report["cohorts"][ck]["ensemble_selective"]["error_detection_auroc"]
        ax1.plot(cov, acc, marker="o", linewidth=2.2, color=color, linestyle=ls, label=f"{label} (AUROC {auc:.2f})")
    ax1.set_xlabel("Coverage (% of biopsies answered; rest abstained)")
    ax1.set_ylabel("Accuracy on answered biopsies")
    ax1.set_xlim(47, 103)
    ax1.set_ylim(0.65, 1.0)
    ax1.set_title("Selective prediction: abstaining on uncertain biopsies")
    ax1.legend(fontsize=8.5, loc="lower left")
    ax1.grid(alpha=0.3)

    # Right: reliability diagram (raw vs temperature-scaled ensemble)
    ax2.plot([0, 1], [0, 1], "--", color="#666666", linewidth=1, label="Perfect calibration")
    for ck, name, col_raw, col_cal in (
        ("pog570", "POG570", "#95c4be", "#0a7466"),
        ("met500", "MET500", "#9ab7cb", "#2a6f97"),
    ):
        raw = report["cohorts"][ck]["calibration_raw"]
        cal = report["cohorts"][ck]["calibration_temp"]
        ax2.plot([b["confidence"] for b in raw["bins"]], [b["accuracy"] for b in raw["bins"]],
                 marker="o", linestyle=":", linewidth=1.6, color=col_raw, label=f"{name} raw (ECE {raw['ece']:.3f})")
        ax2.plot([b["confidence"] for b in cal["bins"]], [b["accuracy"] for b in cal["bins"]],
                 marker="s", linestyle="-", linewidth=2.2, color=col_cal, label=f"{name} T-scaled (ECE {cal['ece']:.3f})")
    ax2.set_xlabel("Predicted top-1 confidence")
    ax2.set_ylabel("Observed accuracy")
    ax2.set_xlim(0.0, 1.02)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_title(f"Confidence calibration (T = {report['design']['temperature']:.2f} fitted on val)")
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def replot_from_json(path: Path = RESULTS / "ensemble.json") -> None:
    report = json.loads(path.read_text())
    plot_ensemble_comparison(report, RESULTS / "figures" / "ensemble_comparison.png")
    plot_selective_and_calibration(report, RESULTS / "figures" / "selective_prediction_and_calibration.png")


def main() -> int:
    t0 = time.time()
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    s = load_setup()
    normals_train, normals_held = s.Xg[~s.g_test], s.Xg[s.g_test]
    va_filled = np.where(np.isnan(s.Xva), np.nanmedian(s.Xtr, axis=0), s.Xva)
    ref = reference_profile(s.train_filled)
    val_mix = make_validation_mixtures(va_filled, normals_held, ref, VAL_FRACTIONS, seed=SEED + 1)

    cache_path = DATA / "tuned_mix_models.joblib"
    if cache_path.exists():
        print(f"Loading cached tuned-mixture models from {cache_path}")
        bundle = joblib.load(cache_path)
        lr_tuned, lgbm_tuned = bundle["logreg_tuned_mix"], bundle["lgbm_tuned_mix"]
    else:
        print("Fitting Stage-9 winning mixture models (u=0.85, copies=3, renorm=True)...")
        X_tuned, y_tuned = build_mixed_training(
            s.Xtr, s.train_filled, s.ytr, normals_train,
            np.random.default_rng(SEED), 0.1, 0.85, 3, ref=ref,
        )
        ts = time.time()
        lr_tuned = logistic_pipeline(k=5000, C=0.01).fit(X_tuned, y_tuned)
        print(f"  fitted logreg_tuned_mix in {time.time() - ts:.0f}s")
        ts = time.time()
        lgbm_tuned = lightgbm_pipeline(k=2000).fit(X_tuned, y_tuned)
        print(f"  fitted lgbm_tuned_mix in {time.time() - ts:.0f}s")
        joblib.dump({"logreg_tuned_mix": lr_tuned, "lgbm_tuned_mix": lgbm_tuned, "genes": s.genes, "ref": ref}, cache_path)
        print(f"  cached models to {cache_path}")
        del X_tuned, y_tuned
        gc.collect()

    classes = lr_tuned.classes_
    assert np.array_equal(classes, lgbm_tuned.classes_), "Class order mismatch between LogReg and LightGBM"

    print("\n=== Step 1: Validation-only blend weight & temperature scaling ===")
    val_X_pool = np.vstack([s.Xva, *[val_mix[a] for a in VAL_FRACTIONS]])
    val_y_pool = np.concatenate([s.yva] * (len(VAL_FRACTIONS) + 1))
    p_lr_val = lr_tuned.predict_proba(val_X_pool)
    p_lg_val = lgbm_tuned.predict_proba(val_X_pool)

    w_star, blend_curve = select_blend_weight(p_lr_val, p_lg_val, val_y_pool, classes)
    p_ens_val = blend_proba(p_lr_val, p_lg_val, w_star)
    T_star = fit_temperature(p_ens_val, val_y_pool, classes)
    p_cal_val = temperature_scale(p_ens_val, T_star)
    val_ll_raw = float(log_loss(val_y_pool, p_ens_val, labels=classes))
    val_ll_cal = float(log_loss(val_y_pool, p_cal_val, labels=classes))
    print(f"  chosen w_logreg = {w_star:.2f} | val log-loss {val_ll_raw:.4f} -> {val_ll_cal:.4f} (T = {T_star:.3f})")

    print("\n=== Step 2: Single evaluation across all 5 cohorts ===")
    e = load_external(s)
    pog_expr, pog_meta = load_pog570()
    Xp = align(pog_expr, s.genes)
    sh_p = ~np.isnan(Xp).all(axis=0)
    Xp[:, sh_p] = quantile_to_reference(Xp[:, sh_p], reference_profile(s.train_filled[:, sh_p]))
    X_tcga_met, y_tcga_met = load_tcga_metastases(s.genes)

    cohorts_data = {
        "tcga_test": (s.Xte, [{t} for t in s.yte]),
        "tcga_metastases": (X_tcga_met, [{t} for t in y_tcga_met]),
        "cptac3": (e.Xc, [{t} for t in e.cp_meta.cancer_type]),
        "met500": (e.Xm, e.allowed),
        "pog570": (Xp, pog_meta["allowed"].tolist()),
    }

    report = {
        "design": {
            "w_logreg": w_star,
            "w_lgbm": float(1.0 - w_star),
            "temperature": T_star,
            "selection_metric": "validation_pool_log_loss",
        },
        "validation": {
            "blend_curve": blend_curve,
            "val_log_loss_raw": val_ll_raw,
            "val_log_loss_temp": val_ll_cal,
        },
        "cohorts": {},
        "paired_tests": {},
    }

    preds = {}
    for ck, (X, allowed) in cohorts_data.items():
        p_lr = lr_tuned.predict_proba(X)
        p_lg = lgbm_tuned.predict_proba(X)
        p_ens = blend_proba(p_lr, p_lg, w_star)
        p_cal = temperature_scale(p_ens, T_star)
        preds[ck] = {
            "logreg": classes[p_lr.argmax(axis=1)],
            "lgbm": classes[p_lg.argmax(axis=1)],
            "ensemble": classes[p_ens.argmax(axis=1)],
        }
        entry = {
            "logreg_tuned_mix": score_proba_cohort(p_lr, classes, allowed),
            "lgbm_tuned_mix": score_proba_cohort(p_lg, classes, allowed),
            "ensemble": score_proba_cohort(p_ens, classes, allowed),
            "calibration_raw": calibration_stats(p_ens, classes, allowed),
            "calibration_temp": calibration_stats(p_cal, classes, allowed),
            "ensemble_selective": selective_stats(p_cal, classes, allowed),
        }
        if ck == "met500":
            liver = (e.met_meta.biopsy_tissue == "liver").to_numpy()
            not_hcc = (e.met_meta.cohort != "HCC").to_numpy()
            pred_e = preds[ck]["ensemble"]
            entry["ensemble_liver_called_LIHC"] = int(((pred_e == "LIHC") & liver & not_hcc).sum())
            entry["ensemble_liver_accuracy"] = float(np.mean([p in a for p, a in zip(pred_e[liver], [a for a, m in zip(allowed, liver) if m])]))
        elif ck == "pog570":
            liver = (pog_meta["BIOPSY_COHORT"] == "Liver").to_numpy()
            not_hcc = (pog_meta["ANALYSIS_COHORT"] != "HCC").to_numpy()
            pred_e = preds[ck]["ensemble"]
            entry["ensemble_liver_called_LIHC"] = int(((pred_e == "LIHC") & liver & not_hcc).sum())
            entry["ensemble_liver_accuracy"] = float(np.mean([p in a for p, a in zip(pred_e[liver], [a for a, m in zip(allowed, liver) if m])]))

        report["cohorts"][ck] = entry
        cov70 = next(r for r in entry["ensemble_selective"]["by_coverage"] if abs(r["coverage"] - 0.7) < 0.02)
        print(
            f"  {ck:16s} | LR {entry['logreg_tuned_mix']['accuracy']:.3f} | LGBM {entry['lgbm_tuned_mix']['accuracy']:.3f} | "
            f"ENS {entry['ensemble']['accuracy']:.3f} (top-3 {entry['ensemble']['top3_accuracy']:.3f}) | "
            f"AUROC {entry['ensemble_selective']['error_detection_auroc']:.3f} | "
            f"acc@70%cov {cov70['accuracy']:.3f} | ECE {entry['calibration_raw']['ece']:.3f}->{entry['calibration_temp']['ece']:.3f}"
        )

    for ck in ("met500", "pog570"):
        allowed = cohorts_data[ck][1]
        report["paired_tests"][ck] = {
            "ensemble_vs_logreg": paired_test(preds[ck]["logreg"], preds[ck]["ensemble"], allowed),
            "ensemble_vs_lgbm": paired_test(preds[ck]["lgbm"], preds[ck]["ensemble"], allowed),
        }
        print(f"  paired {ck.upper()}: ens vs LR p={report['paired_tests'][ck]['ensemble_vs_logreg']['p_value']:.4f} "
              f"({report['paired_tests'][ck]['ensemble_vs_logreg']['only_first_correct']} vs {report['paired_tests'][ck]['ensemble_vs_logreg']['only_second_correct']}) | "
              f"ens vs LGBM p={report['paired_tests'][ck]['ensemble_vs_lgbm']['p_value']:.4f} "
              f"({report['paired_tests'][ck]['ensemble_vs_lgbm']['only_first_correct']} vs {report['paired_tests'][ck]['ensemble_vs_lgbm']['only_second_correct']})")

    plot_ensemble_comparison(report, RESULTS / "figures" / "ensemble_comparison.png")
    plot_selective_and_calibration(report, RESULTS / "figures" / "selective_prediction_and_calibration.png")

    out_path = RESULTS / "ensemble.json"
    out_path.write_text(json.dumps(report, indent=2, default=float))
    print(f"\nSaved {out_path} and figures in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    if "--replot" in sys.argv[1:]:
        replot_from_json()
        print("replotted ensemble figures")
        sys.exit(0)
    sys.exit(main())
