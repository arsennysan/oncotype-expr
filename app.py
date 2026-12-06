"""Interactive Streamlit demo for OncoType-Expr.

Run locally after `python -m src.prepare` and `python -m src.train`:

    streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.external import reference_profile
from src.predict import (
    CANCER_NAMES,
    DATA,
    ROOT,
    SPLIT_NOTE,
    explain,
    load_model,
    parse_expression_table,
    prepare_external_vector,
    top_guesses,
)

RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

st.set_page_config(
    page_title="OncoType-Expr — Tumour Tissue-of-Origin Explorer",
    page_icon="🧬",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading trained model...")
def get_model():
    return load_model()


@st.cache_resource(show_spinner="Loading TCGA samples and expression matrix...")
def get_tcga_data():
    samples = pd.read_csv(DATA / "samples.csv", dtype=str, keep_default_na=False).set_index("sample")
    expr = pd.read_pickle(DATA / "expression.pkl")
    return samples, expr


@st.cache_resource(show_spinner="Computing TCGA training reference profile...")
def get_reference_profile():
    _, genes = get_model()
    samples, expr = get_tcga_data()
    train_ids = samples.index[samples.split == "train"]
    Xtr = expr.loc[train_ids, genes].to_numpy(np.float32)
    Xtr = np.where(np.isnan(Xtr), np.nanmedian(Xtr, axis=0), Xtr)
    return reference_profile(Xtr)


@st.cache_data
def get_split_predictions(split: str) -> pd.DataFrame:
    """Cached top-1 predictions for a split so the user can filter by model errors."""
    pipe, genes = get_model()
    samples, expr = get_tcga_data()
    sub = samples[samples.split == split].copy()
    X = expr.loc[sub.index, genes].to_numpy(np.float32)
    proba = pipe.predict_proba(X)
    top_idx = proba.argmax(axis=1)
    sub["predicted"] = pipe.classes_[top_idx]
    sub["confidence"] = proba[np.arange(len(sub)), top_idx]
    sub["correct"] = sub["predicted"] == sub["cancer_type"]
    return sub


def plot_probabilities(guesses: list[tuple[str, float]], truth: str | None = None):
    labels = [f"{c} — {CANCER_NAMES.get(c, c)}" for c, _ in guesses][::-1]
    probs = [p * 100 for _, p in guesses][::-1]
    colors = [
        "#0a7466" if (truth and c == truth) else ("#2a6f97" if i == 0 else "#9aa5a3")
        for i, (c, _) in enumerate(guesses)
    ][::-1]
    fig, ax = plt.subplots(figsize=(6.8, 2.8))
    bars = ax.barh(labels, probs, color=colors)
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
        x_pos = max(b.get_width(), 0) + 0.005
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
        "Leakage-safe pan-cancer tissue-of-origin classifier on TCGA RNA-seq (32 cancer types, exact SHAP explanations). "
        "**Research & learning demo — not a clinical diagnostic tool.**"
    )

    if not (DATA / "best_model.joblib").exists():
        st.error(
            "No trained model found in `data/processed/`. Run first:\n\n"
            "```bash\npython -m src.download\npython -m src.prepare\npython -m src.train\n```"
        )
        return

    pipe, genes = get_model()
    used_idx = pipe.named_steps["genes"].selected_
    used_genes = set(genes[used_idx])

    tab_explore, tab_upload, tab_bench = st.tabs([
        "Explore TCGA tumours",
        "Upload CSV / TSV profile",
        "Benchmarks & figures",
    ])

    # ── Tab 1: Explore TCGA tumours ─────────────────────────────────────────────
    with tab_explore:
        samples, expr = get_tcga_data()
        c1, c2, c3, c4 = st.columns([1.2, 1.4, 1.1, 1.0])
        with c1:
            split = st.selectbox("Split", ["test", "metastasis", "val"], index=0,
                                 format_func=lambda s: f"{s} ({SPLIT_NOTE[s].split(':')[0]})")
        sub = get_split_predictions(split)
        with c2:
            types = ["All types"] + sorted(sub["cancer_type"].unique().tolist())
            chosen_type = st.selectbox("Filter by true cancer type", types)
        with c3:
            only_errors = st.checkbox("Show only model errors", value=False)
        with c4:
            n_genes = st.slider("Top SHAP genes", min_value=5, max_value=15, value=8)

        pool = sub if chosen_type == "All types" else sub[sub["cancer_type"] == chosen_type]
        if only_errors:
            pool = pool[~pool["correct"]]

        if pool.empty:
            st.info("No tumours match this filter (the model got every sample right here).")
        else:
            sel_col, btn_col = st.columns([3.5, 1.0])
            sample_ids = pool.index.tolist()
            state_key = f"selected_sample_{split}_{chosen_type}_{only_errors}"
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
                    format_func=lambda sid: f"{sid}  |  true: {pool.at[sid, 'cancer_type']}  →  pred: {pool.at[sid, 'predicted']} ({pool.at[sid, 'confidence']:.0%})",
                )
                st.session_state[state_key] = sample_id

            truth = pool.at[sample_id, "cancer_type"]
            x = expr.loc[sample_id, genes].to_numpy(np.float32)
            proba = pipe.predict_proba(x.reshape(1, -1))[0]
            guesses = top_guesses(proba, pipe.classes_, k=5)
            pred_top, pred_prob = guesses[0]

            m1, m2, m3 = st.columns(3)
            m1.metric("True cancer type", f"{truth}", CANCER_NAMES.get(truth, ""))
            m2.metric("Top prediction", f"{pred_top} ({pred_prob:.1%})", CANCER_NAMES.get(pred_top, ""))
            if pred_top == truth:
                m3.metric("Verdict", "Correct ✓", f"Split: {split}")
            else:
                all_order = list(pipe.classes_[np.argsort(proba)[::-1]])
                rank = all_order.index(truth) + 1 if truth in all_order else None
                m3.metric("Verdict", f"Wrong (true is #{rank})", f"Split: {split}")

            st.subheader("Top 5 predicted tissues of origin")
            st.pyplot(plot_probabilities(guesses, truth=truth), width="stretch")

            st.subheader("Genes behind the answer (exact SHAP)")
            if pred_top == truth or truth not in pipe.classes_:
                render_gene_explanation(pipe, x, genes, pred_top, n_genes)
            else:
                left, right = st.columns(2)
                with left:
                    st.markdown(f"**Pushed towards predicted `{pred_top}`**")
                    render_gene_explanation(pipe, x, genes, pred_top, n_genes)
                with right:
                    st.markdown(f"**Pushed towards true `{truth}`**")
                    render_gene_explanation(pipe, x, genes, truth, n_genes)

    # ── Tab 2: Upload CSV / TSV profile ─────────────────────────────────────────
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
        col_opt1, col_opt2 = st.columns(2)
        with col_opt1:
            do_qnorm = st.checkbox(
                "Quantile-normalise to TCGA reference profile (recommended for external TPM / FPKM / RSEM)",
                value=True,
            )
        with col_opt2:
            n_genes_up = st.slider("Top SHAP genes to display", min_value=5, max_value=15, value=8, key="up_genes")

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
                ref = get_reference_profile() if do_qnorm else None
                try:
                    x_up, n_present = prepare_external_vector(parsed.loc[chosen_row], genes, ref_profile=ref)
                except Exception as exc:
                    st.error(str(exc))
                else:
                    matched_model_genes = sum(g in used_genes and pd.notna(parsed.loc[chosen_row].get(g, np.nan)) for g in parsed.columns)
                    st.info(
                        f"Matched **{n_present:,}** of {len(genes):,} TCGA genes "
                        f"(**{matched_model_genes:,}** of {len(used_genes):,} top-variance model genes; "
                        f"missing genes are imputed with the TCGA training median)."
                    )
                    proba = pipe.predict_proba(x_up.reshape(1, -1))[0]
                    guesses = top_guesses(proba, pipe.classes_, k=5)
                    pred_top, pred_prob = guesses[0]
                    st.metric("Top predicted tissue of origin", f"{pred_top} ({pred_prob:.1%})", CANCER_NAMES.get(pred_top, ""))
                    st.pyplot(plot_probabilities(guesses), width="stretch")
                    st.subheader(f"Genes pushing towards `{pred_top}` (exact SHAP)")
                    render_gene_explanation(pipe, x_up, genes, pred_top, n_genes_up)

    # ── Tab 3: Benchmarks & figures ─────────────────────────────────────────────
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
            ("external_metastases_comparison.png", "Primary tumours vs independent metastases (LogReg & LightGBM)"),
            ("pog570_by_site_and_purity.png", "Blind POG570 replication: biopsy site & real tumour purity"),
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
