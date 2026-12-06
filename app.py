"""Interactive Streamlit demo for OncoType-Expr.

Supports:
  - Model switching: Stage 10 T-calibrated Ensemble (LogReg + LightGBM), Stage 9 LogReg (+ tuned
    mixtures), and Stage 3 Baseline LogReg (tumours only).
  - Selective prediction (confidence threshold for abstention).
  - Live side-by-side comparison of Baseline vs Tuned Mixtures on real metastases (POG570,
    MET500, or TCGA metastases) with exact SHAP gene explanations.
  - Custom CSV/TSV expression profile upload with per-sample quantile normalisation.

Run locally:

    streamlit run app.py
"""
from __future__ import annotations

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.ensemble import blend_proba, temperature_scale
from src.external import MET500_TYPES, align, load_met500, quantile_to_reference, reference_profile
from src.predict import (
    CANCER_NAMES,
    DATA,
    ROOT,
    SPLIT_NOTE,
    explain,
    load_model,
    parse_expression_table,
    predict_with_abstention,
    prepare_external_vector,
    top_guesses,
)
from src.tune_mixtures import load_pog570

EXT = ROOT / "data" / "external"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

st.set_page_config(
    page_title="OncoType-Expr — Tumour Tissue-of-Origin Explorer",
    page_icon="🧬",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading trained models...")
def get_models():
    base_pipe, base_genes = load_model()
    info = {
        "base_pipe": base_pipe,
        "base_genes": base_genes,
        "has_tuned": False,
        "w_logreg": 0.8,
        "temperature": 1.061,
    }
    ens_json = RESULTS / "ensemble.json"
    if ens_json.exists():
        d = json.loads(ens_json.read_text()).get("design", {})
        info["w_logreg"] = float(d.get("w_logreg", 0.8))
        info["temperature"] = float(d.get("temperature", 1.061))

    tuned_path = DATA / "tuned_mix_models.joblib"
    if tuned_path.exists():
        b = joblib.load(tuned_path)
        info["lr_mix"] = b["logreg_tuned_mix"]
        info["lgbm_mix"] = b["lgbm_tuned_mix"]
        info["mix_genes"] = np.asarray(b["genes"])
        info["mix_ref"] = np.asarray(b["ref"], dtype=np.float32)
        info["has_tuned"] = True
    return info


@st.cache_resource(show_spinner="Loading TCGA samples and expression matrix...")
def get_tcga_data():
    samples = pd.read_csv(DATA / "samples.csv", dtype=str, keep_default_na=False).set_index("sample")
    expr = pd.read_pickle(DATA / "expression.pkl")
    return samples, expr


@st.cache_resource(show_spinner="Computing TCGA training reference profile...")
def get_base_reference_profile():
    models = get_models()
    samples, expr = get_tcga_data()
    train_ids = samples.index[samples.split == "train"]
    Xtr = expr.loc[train_ids, models["base_genes"]].to_numpy(np.float32)
    Xtr = np.where(np.isnan(Xtr), np.nanmedian(Xtr, axis=0), Xtr)
    return reference_profile(Xtr)


def predict_proba_for_mode(mode: str, X: np.ndarray, models: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return `(proba_matrix, classes)` for the selected model mode."""
    if mode == "Baseline LogReg (tumours only)":
        pipe = models["base_pipe"]
        return pipe.predict_proba(X), pipe.classes_
    if mode == "LogReg (+ tuned mixtures)":
        pipe = models["lr_mix"]
        return pipe.predict_proba(X), pipe.classes_
    # Stage 10 T-calibrated Ensemble
    p_lr = models["lr_mix"].predict_proba(X)
    p_lg = models["lgbm_mix"].predict_proba(X)
    p_ens = blend_proba(p_lr, p_lg, models["w_logreg"])
    return temperature_scale(p_ens, models["temperature"]), models["lr_mix"].classes_


def genes_and_explainer_for_mode(mode: str, models: dict):
    """Return `(genes, logistic_pipe_for_shap, ref_profile)` for the active mode."""
    if mode == "Baseline LogReg (tumours only)":
        return models["base_genes"], models["base_pipe"], get_base_reference_profile()
    return models["mix_genes"], models["lr_mix"], models["mix_ref"]


@st.cache_data
def get_split_predictions(split: str, mode: str) -> pd.DataFrame:
    """Cached top-1 predictions for a TCGA split under the selected model mode."""
    models = get_models()
    samples, expr = get_tcga_data()
    genes = models["base_genes"] if mode == "Baseline LogReg (tumours only)" else models["mix_genes"]
    sub = samples[samples.split == split].copy()
    X = expr.loc[sub.index, genes].to_numpy(np.float32)
    proba, classes = predict_proba_for_mode(mode, X, models)
    top_idx = proba.argmax(axis=1)
    sub["predicted"] = classes[top_idx]
    sub["confidence"] = proba[np.arange(len(sub)), top_idx]
    sub["correct"] = sub["predicted"] == sub["cancer_type"]
    return sub


@st.cache_resource(show_spinner="Loading metastasis cohort for Baseline vs Tuned Mixtures comparison...")
def get_metastasis_comparison(cohort_name: str) -> dict:
    """Load and score Baseline vs LogReg-tuned-mix vs Ensemble on POG570, MET500, or TCGA metastases."""
    models = get_models()
    samples, tcga_expr = get_tcga_data()
    train_ids = samples.index[samples.split == "train"]

    def train_filled(genes):
        Xtr = tcga_expr.loc[train_ids, genes].to_numpy(np.float32)
        return np.where(np.isnan(Xtr), np.nanmedian(Xtr, axis=0), Xtr)

    if cohort_name == "POG570 (blind metastases, BC Cancer)":
        expr_df, meta = load_pog570()
        allowed = meta["allowed"].tolist()
        sites = meta["BIOPSY_COHORT"].astype(str).tolist()
        cohorts = meta["ANALYSIS_COHORT"].astype(str).tolist()
        purities = meta["TUMOUR_CONTENT"].tolist()
        sample_ids = meta.index.tolist()
        is_external = True
    elif cohort_name == "MET500 (metastases, U. Michigan)":
        expr_df, meta = load_met500()
        allowed = [MET500_TYPES[c] for c in meta["cohort"]]
        sites = meta["biopsy_tissue"].astype(str).tolist()
        cohorts = meta["cohort"].astype(str).tolist()
        purities = meta["tc"].tolist()
        sample_ids = meta.index.tolist()
        is_external = True
    else:
        sub = samples[samples.split == "metastasis"]
        expr_df = tcga_expr.loc[sub.index]
        allowed = [{t} for t in sub["cancer_type"]]
        sites = ["TCGA metastasis"] * len(sub)
        cohorts = sub["cancer_type"].tolist()
        purities = [None] * len(sub)
        sample_ids = sub.index.tolist()
        is_external = False

    def prepare_matrix(genes):
        X = align(expr_df, genes)
        if is_external:
            tf = train_filled(genes)
            sh = ~np.isnan(X).all(axis=0)
            X[:, sh] = quantile_to_reference(X[:, sh], reference_profile(tf[:, sh]))
        return X

    X_base = prepare_matrix(models["base_genes"])
    X_mix = prepare_matrix(models["mix_genes"])

    p_base, cls_base = predict_proba_for_mode("Baseline LogReg (tumours only)", X_base, models)
    p_mix, cls_mix = predict_proba_for_mode("LogReg (+ tuned mixtures)", X_mix, models)
    p_ens, cls_ens = predict_proba_for_mode("Ensemble (LogReg + LightGBM, T-calibrated)", X_mix, models)

    pred_base = cls_base[p_base.argmax(axis=1)]
    pred_mix = cls_mix[p_mix.argmax(axis=1)]
    pred_ens = cls_ens[p_ens.argmax(axis=1)]

    table = pd.DataFrame({
        "sample_id": sample_ids,
        "cohort": cohorts,
        "biopsy_site": sites,
        "purity": purities,
        "allowed": allowed,
        "base_pred": pred_base,
        "base_conf": p_base.max(axis=1),
        "base_ok": [p in a for p, a in zip(pred_base, allowed)],
        "mix_pred": pred_mix,
        "mix_conf": p_mix.max(axis=1),
        "mix_ok": [p in a for p, a in zip(pred_mix, allowed)],
        "ens_pred": pred_ens,
        "ens_conf": p_ens.max(axis=1),
        "ens_ok": [p in a for p, a in zip(pred_ens, allowed)],
    }).set_index("sample_id")
    return {"table": table, "X_base": X_base, "X_mix": X_mix, "p_base": p_base, "p_mix": p_mix, "p_ens": p_ens}


def plot_probabilities(guesses: list[tuple[str, float]], truth: set[str] | str | None = None, threshold: float = 0.0):
    truth_set = {truth} if isinstance(truth, str) else (set(truth) if truth else set())
    labels = [f"{c} — {CANCER_NAMES.get(c, c)}" for c, _ in guesses][::-1]
    probs = [p * 100 for _, p in guesses][::-1]
    colors = [
        "#0a7466" if c in truth_set else ("#2a6f97" if i == 0 else "#9aa5a3")
        for i, (c, _) in enumerate(guesses)
    ][::-1]
    fig, ax = plt.subplots(figsize=(6.8, 2.8))
    bars = ax.barh(labels, probs, color=colors)
    if threshold > 0:
        ax.axvline(threshold * 100, color="#b8600e", linestyle="--", linewidth=1.2, label=f"Abstain threshold ({threshold:.0%})")
        ax.legend(fontsize=8, loc="lower right")
    ax.set_xlim(0, 108)
    ax.set_xlabel("Predicted probability (%)")
    ax.grid(axis="x", alpha=0.25)
    for b, p in zip(bars, probs):
        ax.text(p + 1.2, b.get_y() + b.get_height() / 2, f"{p:.1f}%", va="center", fontsize=9)
    fig.tight_layout()
    return fig


def plot_shap_genes(table: pd.DataFrame, target_type: str):
    d = table.iloc[::-1]
    colors = ["#0a7466" if m else "#4d8b82" for m in d["known_marker"]]
    labels = [f"{g} ★" if m else g for g, m in zip(d["gene"], d["known_marker"])]
    fig, ax = plt.subplots(figsize=(6.2, max(2.8, 0.34 * len(d))))
    bars = ax.barh(labels, d["push"], color=colors)
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_xlabel(f"Exact SHAP push towards {target_type}")
    ax.grid(axis="x", alpha=0.25)
    for b, z in zip(bars, d["z"]):
        x_pos = max(b.get_width(), 0) + 0.004
        ax.text(x_pos, b.get_y() + b.get_height() / 2, f"{z:+.1f} SD", va="center", fontsize=8.5, color="#333333")
    fig.tight_layout()
    return fig


def render_gene_explanation(pipe, x: np.ndarray, genes: np.ndarray, cancer_type: str, n_genes: int):
    table = explain(pipe, x, genes, cancer_type, n=n_genes)
    st.pyplot(plot_shap_genes(table, cancer_type), width="stretch")
    display_df = table.assign(
        push=table["push"].map(lambda v: f"{v:+.3f}"),
        z=table["z"].map(lambda v: f"{v:+.1f} SD"),
        known_marker=table["known_marker"].map(lambda m: "Yes ★" if m else ""),
    ).rename(columns={"gene": "Gene", "push": "SHAP push", "z": "Expression vs avg", "known_marker": "Known marker"})
    st.dataframe(display_df, hide_index=True, width="stretch")


def main():
    st.title("🧬 OncoType-Expr")
    st.caption(
        "Leakage-safe pan-cancer tissue-of-origin classifier on TCGA RNA-seq (32 cancer types, exact SHAP explanations, "
        "mixture-augmented metastasis models & calibrated abstention). **Research & learning demo — not a diagnostic tool.**"
    )

    if not (DATA / "best_model.joblib").exists():
        st.error(
            "No trained model found in `data/processed/`. Run first:\n\n"
            "```bash\npython -m src.download\npython -m src.prepare\npython -m src.train\n```"
        )
        return

    models = get_models()

    # ── Sidebar controls: model selector & abstention threshold ─────────────────
    with st.sidebar:
        st.header("Model settings")
        available_modes = (
            [
                "Ensemble (LogReg + LightGBM, T-calibrated)",
                "LogReg (+ tuned mixtures)",
                "Baseline LogReg (tumours only)",
            ]
            if models["has_tuned"]
            else ["Baseline LogReg (tumours only)"]
        )
        mode = st.selectbox("Active classifier", available_modes, index=0)
        if not models["has_tuned"]:
            st.info("Run `python -m src.ensemble` once to enable the tuned-mixture and ensemble models.")
        else:
            st.caption(
                f"Ensemble: `w_LR={models['w_logreg']:.2f}`, `w_LGBM={1 - models['w_logreg']:.2f}`, "
                f"`T={models['temperature']:.2f}` (fitted on validation only)."
            )

        abstain_pct = st.slider(
            "Abstention threshold (%)",
            min_value=0,
            max_value=95,
            value=80,
            step=5,
            help="If top-1 probability is below this threshold, the model flags the sample as UNCERTAIN / ABSTAIN "
                 "(at 80%, MET500 accuracy rises to 89.1% and POG570 to 91.2%). Set to 0% to never abstain.",
        )
        threshold = abstain_pct / 100.0
        n_genes = st.slider("Top SHAP genes", min_value=5, max_value=15, value=8)

    genes, shap_pipe, ref_profile = genes_and_explainer_for_mode(mode, models)
    used_genes = set(genes[shap_pipe.named_steps["genes"].selected_])

    tab_explore, tab_compare, tab_upload, tab_bench = st.tabs([
        "Explore TCGA tumours",
        "Baseline vs Mixtures (Metastases)",
        "Upload CSV / TSV profile",
        "Benchmarks & figures",
    ])

    # ── Tab 1: Explore TCGA tumours ─────────────────────────────────────────────
    with tab_explore:
        samples, expr = get_tcga_data()
        c1, c2, c3 = st.columns([1.3, 1.5, 1.2])
        with c1:
            split = st.selectbox("Split", ["test", "metastasis", "val"], index=0,
                                 format_func=lambda s: f"{s} ({SPLIT_NOTE[s].split(':')[0]})")
        sub = get_split_predictions(split, mode)
        with c2:
            types = ["All types"] + sorted(sub["cancer_type"].unique().tolist())
            chosen_type = st.selectbox("Filter by true cancer type", types)
        with c3:
            st.write("")
            only_errors = st.checkbox("Show only model errors", value=False)

        pool = sub if chosen_type == "All types" else sub[sub["cancer_type"] == chosen_type]
        if only_errors:
            pool = pool[~pool["correct"]]

        if pool.empty:
            st.info("No tumours match this filter (the active model got every sample right here).")
        else:
            sel_col, btn_col = st.columns([3.5, 1.0])
            sample_ids = pool.index.tolist()
            state_key = f"selected_sample_{split}_{mode}_{chosen_type}_{only_errors}"
            if state_key not in st.session_state or st.session_state[state_key] not in sample_ids:
                st.session_state[state_key] = sample_ids[0]
            with btn_col:
                st.write("")
                st.write("")
                if st.button("🎲 Random tumour", width="stretch"):
                    st.session_state[state_key] = str(np.random.default_rng().choice(sample_ids))
            with sel_col:
                sample_id = st.selectbox(
                    f"Select tumour ({len(sample_ids)} available)",
                    sample_ids,
                    index=sample_ids.index(st.session_state[state_key]),
                    format_func=lambda sid: (
                        f"{sid}  |  true: {pool.at[sid, 'cancer_type']}  →  "
                        f"pred: {pool.at[sid, 'predicted']} ({pool.at[sid, 'confidence']:.0%})"
                    ),
                )
                st.session_state[state_key] = sample_id

            truth = pool.at[sample_id, "cancer_type"]
            x = expr.loc[sample_id, genes].to_numpy(np.float32)
            proba, classes = predict_proba_for_mode(mode, x.reshape(1, -1), models)
            proba = proba[0]
            call = predict_with_abstention(proba, classes, threshold=threshold)
            guesses = top_guesses(proba, classes, k=5)
            pred_top, pred_prob = call["prediction"], call["confidence"]

            if call["abstained"]:
                st.warning(
                    f"**ABSTAIN / UNCERTAIN:** top confidence is **{pred_prob:.1%}** (< {threshold:.0%} threshold). "
                    f"Top differential guess is `{pred_top}` ({CANCER_NAMES.get(pred_top, '')})."
                )
            m1, m2, m3 = st.columns(3)
            m1.metric("True cancer type", truth, CANCER_NAMES.get(truth, ""))
            m2.metric("Top prediction", f"{pred_top} ({pred_prob:.1%})", CANCER_NAMES.get(pred_top, ""))
            if call["abstained"]:
                m3.metric("Verdict", "Abstained", f"Top guess {'matches' if pred_top == truth else 'differs from'} truth")
            elif pred_top == truth:
                m3.metric("Verdict", "Correct ✓", f"Split: {split}")
            else:
                all_order = list(classes[np.argsort(proba)[::-1]])
                rank = all_order.index(truth) + 1 if truth in all_order else None
                m3.metric("Verdict", f"Wrong (true is #{rank})", f"Split: {split}")

            st.subheader("Top 5 predicted tissues of origin")
            st.pyplot(plot_probabilities(guesses, truth=truth, threshold=threshold), width="stretch")

            shap_note = " (from LogReg component of Ensemble)" if mode.startswith("Ensemble") else ""
            st.subheader(f"Genes behind the answer{shap_note}")
            if pred_top == truth or truth not in classes:
                render_gene_explanation(shap_pipe, x, genes, pred_top, n_genes)
            else:
                left, right = st.columns(2)
                with left:
                    st.markdown(f"**Pushed towards predicted `{pred_top}`**")
                    render_gene_explanation(shap_pipe, x, genes, pred_top, n_genes)
                with right:
                    st.markdown(f"**Pushed towards true `{truth}`**")
                    render_gene_explanation(shap_pipe, x, genes, truth, n_genes)

    # ── Tab 2: Baseline vs Tuned Mixtures on Metastases ─────────────────────────
    with tab_compare:
        if not models["has_tuned"]:
            st.info("Run `python -m src.ensemble` first to cache `data/processed/tuned_mix_models.joblib` and enable live comparison.")
        else:
            st.markdown(
                "Compare **Baseline (tumours only)** vs **LogReg (+ tuned mixtures)** vs **T-calibrated Ensemble** "
                "on real metastatic biopsies, with side-by-side SHAP gene contributions."
            )
            cohort_opts = []
            if (EXT / "POG570_TPM_expression.txt.gz").exists() and (EXT / "Table_S1_Demographics.xlsx").exists():
                cohort_opts.append("POG570 (blind metastases, BC Cancer)")
            if (EXT / "met500_log2tpm.txt.gz").exists() and (EXT / "met500_meta.txt").exists():
                cohort_opts.append("MET500 (metastases, U. Michigan)")
            cohort_opts.append("TCGA metastases (n=394)")

            c1, c2, c3 = st.columns([1.8, 1.3, 1.4])
            with c1:
                cohort_choice = st.selectbox("Metastasis cohort", cohort_opts, index=0)
            cmp = get_metastasis_comparison(cohort_choice)
            tbl = cmp["table"]
            with c2:
                sites = ["All biopsy sites"] + sorted(tbl["biopsy_site"].unique().tolist())
                site_filter = st.selectbox("Biopsy site", sites, index=sites.index("Liver") if "Liver" in sites else 0)
            with c3:
                case_filter = st.selectbox(
                    "Filter cases",
                    [
                        "Fixed by tuned mixtures (Baseline wrong -> Mix right)",
                        "All biopsies",
                        "Disagreements between Baseline & Mix",
                        "Still wrong under Ensemble",
                    ],
                    index=0,
                )

            sub_t = tbl if site_filter == "All biopsy sites" else tbl[tbl["biopsy_site"] == site_filter]
            if case_filter.startswith("Fixed"):
                sub_t = sub_t[(~sub_t["base_ok"]) & (sub_t["mix_ok"])]
            elif case_filter.startswith("Disagreements"):
                sub_t = sub_t[sub_t["base_pred"] != sub_t["mix_pred"]]
            elif case_filter.startswith("Still wrong"):
                sub_t = sub_t[~sub_t["ens_ok"]]

            # Summary metrics for the selected cohort / site
            site_all = tbl if site_filter == "All biopsy sites" else tbl[tbl["biopsy_site"] == site_filter]
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Samples in view", f"{len(site_all)}")
            s2.metric("Baseline accuracy", f"{site_all['base_ok'].mean():.1%}")
            s3.metric("LogReg tuned mix", f"{site_all['mix_ok'].mean():.1%}",
                      f"{(site_all['mix_ok'].mean() - site_all['base_ok'].mean()):+.1%}")
            s4.metric("Ensemble (w=0.8)", f"{site_all['ens_ok'].mean():.1%}",
                      f"{(site_all['ens_ok'].mean() - site_all['base_ok'].mean()):+.1%}")

            if sub_t.empty:
                st.info("No biopsies match this filter.")
            else:
                ids = sub_t.index.tolist()
                chosen_id = st.selectbox(
                    f"Select metastasis biopsy ({len(ids)} matching)",
                    ids,
                    format_func=lambda sid: (
                        f"{sid}  |  true: {sub_t.at[sid, 'cohort']} ({sub_t.at[sid, 'biopsy_site']}"
                        + (f", purity {sub_t.at[sid, 'purity']}%" if pd.notna(sub_t.at[sid, "purity"]) else "")
                        + f")  |  Base: {sub_t.at[sid, 'base_pred']} → Mix: {sub_t.at[sid, 'mix_pred']}"
                    ),
                )
                row_idx = tbl.index.get_loc(chosen_id)
                meta_row = tbl.loc[chosen_id]
                allowed_set = meta_row["allowed"]
                ens_call = predict_with_abstention(cmp["p_ens"][row_idx], models["lr_mix"].classes_, threshold=threshold)

                col_a, col_b, col_c = st.columns(3)
                col_a.metric(
                    "Baseline (tumours only)",
                    f"{meta_row['base_pred']} ({meta_row['base_conf']:.1%})",
                    "Correct ✓" if meta_row["base_ok"] else f"Wrong (true: {'/'.join(sorted(allowed_set))})",
                )
                col_b.metric(
                    "LogReg (+ tuned mixtures)",
                    f"{meta_row['mix_pred']} ({meta_row['mix_conf']:.1%})",
                    "Correct ✓" if meta_row["mix_ok"] else f"Wrong (true: {'/'.join(sorted(allowed_set))})",
                )
                col_c.metric(
                    "Ensemble (T-calibrated)",
                    f"{meta_row['ens_pred']} ({meta_row['ens_conf']:.1%})",
                    "Abstained" if ens_call["abstained"] else ("Correct ✓" if meta_row["ens_ok"] else "Wrong"),
                )

                left, right = st.columns(2)
                with left:
                    st.markdown(f"**Baseline SHAP — why it predicted `{meta_row['base_pred']}`**")
                    render_gene_explanation(models["base_pipe"], cmp["X_base"][row_idx], models["base_genes"], meta_row["base_pred"], n_genes)
                with right:
                    st.markdown(f"**Tuned Mixtures SHAP — why it predicted `{meta_row['mix_pred']}`**")
                    render_gene_explanation(models["lr_mix"], cmp["X_mix"][row_idx], models["mix_genes"], meta_row["mix_pred"], n_genes)

    # ── Tab 3: Upload CSV / TSV profile ─────────────────────────────────────────
    with tab_upload:
        st.markdown(
            "Upload a gene-expression CSV or TSV with **HGNC gene symbols** (`ALB`, `MLANA`, `ESR1`, ...). "
            "Both **tall** (`gene, expression`) and **wide** (`samples × genes`) formats are detected automatically."
        )
        samples, expr = get_tcga_data()
        example_id = samples.index[samples.split == "test"][0]
        example_df = pd.DataFrame({"gene": genes, example_id: expr.loc[example_id, genes].to_numpy(np.float32)})
        st.download_button(
            "⬇️ Download example CSV (one TCGA test tumour)",
            data=example_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{example_id}_expression.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Choose a CSV or TSV file", type=["csv", "tsv", "txt"])
        do_qnorm = st.checkbox(
            "Quantile-normalise to TCGA reference profile (recommended for external TPM / FPKM / RSEM)",
            value=True,
        )

        if uploaded is not None:
            sep = "\t" if uploaded.name.lower().endswith((".tsv", ".txt")) else ","
            try:
                raw_df = pd.read_csv(uploaded, sep=sep)
                parsed = parse_expression_table(raw_df, genes)
            except Exception as exc:
                st.error(f"Could not parse uploaded file: {exc}")
                parsed = None

            if parsed is not None:
                chosen_row = st.selectbox("Sample in uploaded file", parsed.index.tolist())
                ref = ref_profile if do_qnorm else None
                try:
                    x_up, n_present = prepare_external_vector(parsed.loc[chosen_row], genes, ref_profile=ref)
                except Exception as exc:
                    st.error(str(exc))
                else:
                    matched_model_genes = sum(g in used_genes and pd.notna(parsed.loc[chosen_row].get(g, np.nan)) for g in parsed.columns)
                    st.info(
                        f"Active model: **{mode}** | Matched **{n_present:,}** of {len(genes):,} genes "
                        f"(**{matched_model_genes:,}** of {len(used_genes):,} top-variance genes; "
                        f"missing genes imputed with TCGA training median)."
                    )
                    proba, classes = predict_proba_for_mode(mode, x_up.reshape(1, -1), models)
                    proba = proba[0]
                    call = predict_with_abstention(proba, classes, threshold=threshold)
                    guesses = top_guesses(proba, classes, k=5)
                    pred_top, pred_prob = call["prediction"], call["confidence"]

                    if call["abstained"]:
                        st.warning(
                            f"**ABSTAIN / UNCERTAIN:** top confidence **{pred_prob:.1%}** is below the {threshold:.0%} threshold."
                        )
                    st.metric("Top predicted tissue of origin", f"{pred_top} ({pred_prob:.1%})", CANCER_NAMES.get(pred_top, ""))
                    st.pyplot(plot_probabilities(guesses, threshold=threshold), width="stretch")
                    st.subheader(f"Genes pushing towards `{pred_top}` (exact SHAP)")
                    render_gene_explanation(shap_pipe, x_up, genes, pred_top, n_genes)

    # ── Tab 4: Benchmarks & figures ─────────────────────────────────────────────
    with tab_bench:
        st.markdown("Saved evaluation metrics and figures from `results/`.")
        if (RESULTS / "tune_mixtures.json").exists():
            tm = json.loads((RESULTS / "tune_mixtures.json").read_text())
            rows = []
            for key, r in tm["models"].items():
                rows.append({
                    "Model": key,
                    "TCGA test": round(r["tcga_test"]["accuracy"], 3),
                    "TCGA mets": round(r["tcga_metastases"]["accuracy"], 3),
                    "CPTAC-3": round(r["cptac3"]["accuracy"], 3),
                    "MET500": round(r["met500"]["accuracy"], 3),
                    "POG570 (blind)": round(r["pog570"]["overall"]["accuracy"], 3),
                    "POG570 liver -> LIHC": r["pog570"]["liver_called_LIHC"],
                })
            st.subheader("Stage 9 summary: primary tumours vs independent metastases")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        fig_pairs = [
            ("extra_cohorts_overview.png", "Stage 11: Grand 6-cohort benchmark & PCAWG non-TCGA international cohorts"),
            ("ccle_cell_lines_breakdown.png", "Stage 11: CCLE pure cancer cell lines (0% normal tissue) stress test"),
            ("external_metastases_comparison.png", "Stage 9: Primary tumours vs independent metastases (LogReg & LightGBM)"),
            ("pog570_by_site_and_purity.png", "Stage 9: Blind POG570 replication — biopsy site & real tumour purity"),
            ("ensemble_comparison.png", "Stage 10: Single models vs Ensemble (LogReg + LightGBM)"),
            ("selective_prediction_and_calibration.png", "Stage 10: Selective prediction (abstention) & calibration"),
            ("confusion_matrix.png", "TCGA test confusion matrix (32 cancer types)"),
            ("umap_cancer_types.png", "UMAP of TCGA primary tumours"),
        ]
        for fname, caption in fig_pairs:
            p = FIGURES / fname
            if p.exists():
                st.image(str(p), caption=caption, width="stretch")


if __name__ == "__main__":
    main()
