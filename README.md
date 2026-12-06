# OncoType-Expr

[![tests](https://github.com/arsennysan/oncotype-expr/actions/workflows/tests.yml/badge.svg)](https://github.com/arsennysan/oncotype-expr/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Which tissue did a tumour come from? A pan-cancer classifier on TCGA RNA-seq, built to be leakage-safe and interpretable.**

About 3–5% of cancer patients present with metastases whose primary site cannot be found ("cancer of unknown primary"). Gene-expression classifiers are one way to suggest the tissue of origin. This project builds such a classifier on public TCGA data and focuses on doing it honestly: no information from the test set leaks into training, the metrics hold up under class imbalance, and the errors are explained biologically.

> **Status:** complete (all roadmap items done): data, exploration, models, SHAP interpretation, robustness checks, external validation on CPTAC-3, MET500, and blind POG570, normal-tissue background experiment (negative), validation-tuned tumour/normal mixture augmentation for Logistic Regression and LightGBM (positive), and an interactive Streamlit demo app. See [Roadmap](#roadmap).

**Highlights**

- Test macro-F1 **0.956**, accuracy **97.0%**, right answer in the top three for **99.8%** of tumours (32 cancer types).
- The model's top genes are textbook tissue markers: STAR, MLANA, KLK2, TG and DBH rank **#1** for their tissue; ALB, WT1 and SFTPB rank #2.
- **Metastases** it never saw: 92% accuracy, 98% top-3. **Hospitals** it never saw: macro-F1 drops only from 0.938 to 0.916.
- **50 genes** give over 90% of the full performance; 500 genes match it.
- **Independent cohorts**, no retraining: 90.8% accuracy (top-3 99.3%) on CPTAC-3 primary tumours from other hospitals; 65.7% (top-3 81%) on MET500 metastases, where the main failure is reading the organ the biopsy came from.
- Adding GTEx normal tissues as background classes does **not** fix that (MET500 66.4% → 62.9%), and the notebook explains why (in a multinomial model, the LIHC-vs-BRCA comparison ignores the background class).
- **Training on tumour + normal-tissue mixtures helps on both metastasis cohorts and both model families:** on a brand-new blind metastasis cohort (**POG570**, BC Cancer, 380 metastases), validation-tuned mixtures lift Logistic Regression from **61.3% → 77.6%** (liver metastases 44.1% → 74.9%, liver mets called LIHC 89 → 24, exact McNemar p = 6.4·10⁻¹⁴) and lift LightGBM from **63.2% → 74.5%** (p = 1.8·10⁻⁸), while LightGBM + tuned mixtures also achieves the best scores on **MET500** (**71.6%**, top-3 83.3%, p = 0.0003 vs baseline) and **CPTAC-3** (**95.9%**, up from 89.4%).
- **Selective prediction (abstention) & calibration:** blending `LogReg + tuned mix` and `LightGBM + tuned mix` (`w = 0.8` chosen on validation log-loss) reaches **97.2%** on TCGA test and **78.2%** on blind POG570; abstaining when top-1 confidence is below **0.80** lifts accuracy to **89.1%** on MET500 and **91.2%** on POG570 (~60% coverage), and at **≥ 0.90** reaches **90.7%** / **94.0%** (error-detection AUROC 0.84 / 0.82).
- **6-cohort validation (primary, metastatic, international, and in vitro):** on **PCAWG non-TCGA** (353 international tumours from AU, EU, JP, UK, DE), accuracy reaches **93.5%** (`LightGBM + tuned mix`, top-3 **98.3%**; 100% on Kidney, Liver HCC, and DLBC; 98.9% on Ovarian); on **CCLE pure cancer cell lines** (827 lines grown in vitro with 0% normal stroma), accuracy drops to **42.8–46.4%**, cleanly exposing the domain boundary between clinical bulk biopsies and plastic-adapted cell cultures.
- Found and fixed a data trap: ~3,000 genes are missing only in certain sequencing batches, so imputing them would let the model recognise the batch instead of the tumour.

## Results

Test set: 1,452 primary tumours, 32 cancer types, scored once after model choice on the validation set.

| Model | Macro-F1 | Balanced accuracy | Accuracy | Top-3 accuracy |
|---|---|---|---|---|
| Majority class (reference) | 0.006 | 0.031 | 0.113 | 0.127 |
| **Logistic regression** (L2, C = 0.1, 5,000 genes), chosen on validation | **0.956** | **0.958** | **0.970** | **0.998** |
| LightGBM (2,000 genes) | 0.930 | 0.934 | 0.957 | 0.992 |

**Where the model errs.** 44 of 1,452 test tumours are misclassified, and the errors concentrate in biologically close pairs:

| Confusion | Errors | Why it is expected |
|---|---|---|
| Colon (COAD) ↔ rectum (READ) | 19 | Essentially one disease, colorectal adenocarcinoma, split by anatomical site |
| Oesophagus (ESCA) ↔ stomach (STAD) | 4 | Oesophageal adenocarcinoma near the junction is molecularly close to gastric cancer |
| Low-grade glioma (LGG) ↔ glioblastoma (GBM) | 2 | A grading continuum of the same tissue |
| Kidney clear-cell (KIRC) ↔ papillary (KIRP) | 2 | Two subtypes of renal cell carcinoma |
| Cervix (CESC) ↔ endometrium (UCEC) | 2 | Neighbouring parts of the uterus |

The right answer is among the top three guesses for 99.8% of tumours.

![Confusion matrix](results/figures/confusion_matrix.png)

## What the exploration showed

![UMAP of TCGA tumours](results/figures/umap_cancer_types.png)

- Most cancer types form their own clusters (87% of a tumour's 15 nearest neighbours share its type). Organs with a shared origin sit together: kidney subtypes, liver and bile ducts, the digestive tract, and **squamous cancers of different organs** (head and neck, lung, cervix, oesophagus), where cell type matters more than organ.
- Breast cancer splits into two clouds; the smaller one is the basal-like ("triple-negative") subtype.
- **Collection-site signal:** within breast cancer, the hospital that collected a sample can be guessed from expression at about twice the chance rate (15% vs 7%). The signal is weak next to the differences between cancer types, but it is real, so a held-out-site test is on the roadmap.

Details and explanations (in Russian) are in [`notebooks/01_explore.ipynb`](notebooks/01_explore.ipynb).

## What the model looks at (SHAP)

For logistic regression, a gene's SHAP value is exact: coefficient × standardised expression (checked against `shap.LinearExplainer`, difference 2·10⁻⁸). Averaging over each cancer type's test tumours gives its most important genes. The list of known markers was written down **before** looking at the results.

![Top genes per cancer type](results/figures/shap_top_genes.png)

| Cancer type | Known marker | Rank among 5,000 genes |
|---|---|---|
| Adrenocortical (ACC) | STAR | 1 |
| Melanoma, skin and eye (SKCM, UVM) | MLANA | 1 |
| Prostate (PRAD) | KLK2 | 1 |
| Thyroid (THCA) | TG | 1 |
| Pheochromocytoma (PCPG) | DBH | 1 |
| Liver (LIHC) | ALB | 2 |
| Ovary (OV) | WT1 | 2 |
| Lung adenocarcinoma (LUAD) | SFTPB | 2 |
| Bladder (BLCA), mesothelioma (MESO), pancreas (PAAD) | UPK2, UPK3B, CPA2 | 3 |
| Testis (TGCT) | POU5F1 | 5 |

Of 55 markers present in the gene set, 27 are in the top 10 for their tissue and 42 in the top 50 ([full table](results/marker_check.csv)). Two findings stand out:

- **Shared lineage markers rank low.** PAX8 (kidney, ovary, endometrium) and KRT5 (all squamous cancers) are real markers but do not separate classes, so the model relies on other genes.
- **The model partly reads the surrounding normal tissue.** For squamous lung cancer (LUSC) the top genes are surfactants SFTPA1/SFTPA2/SFTPB, which come from normal lung alveoli, not tumour cells. This works for primary tumours and predicts trouble for metastases, which is what the robustness check found.

## Robustness

The test set was used once and is not touched here; checks 2 and 3 use the training and validation tumours only (`src/robustness.py`).

**1. Metastases** (394 TCGA metastases, never seen in training; the model learned on primary tumours only).

| | n | Accuracy |
|---|---|---|
| All metastases | 394 | 0.924 (top-3: 0.980) |
| Melanoma | 368 | 0.932 |
| Other types | 26 | 0.808 |

Melanoma errors are mostly sarcoma (12; spindle-cell melanomas can look like sarcoma even under the microscope) and uveal melanoma (4, the same melanocyte lineage). Two breast cancer metastases were called liver cancer and mesothelioma, most likely because they were sampled from the liver and pleura: the same normal-tissue effect seen in the SHAP analysis.

**2. Hospitals the model never saw.** Five-fold cross-validation on 8,224 tumours from 680 collection sites, split at random vs. grouped by site (`GroupKFold`), so every held-out tumour comes from an unseen hospital.

| Split | Macro-F1 | Accuracy |
|---|---|---|
| Random | 0.938 | 0.957 |
| Unseen sites | 0.916 | 0.942 |

The drop is small: the model uses a little site-specific signal, but its main signal transfers to new centres.

**3. How many genes are enough?** Genes ranked by model weight, model refitted on the top k, scored on validation.

![Gene budget](results/figures/gene_budget.png)

50 genes reach macro-F1 0.909 (over 90% of the best), 500 genes reach the maximum of 0.946, and more genes add only noise. A targeted panel of a few hundred genes would be enough in principle.

Explanations in Russian: [`notebooks/02_interpret_and_robustness.ipynb`](notebooks/02_interpret_and_robustness.ipynb).

## External validation on independent data

The TCGA-trained model, unchanged, applied to two cohorts collected by other groups with other pipelines (`src/external.py`):

- **CPTAC-3**: 1,266 primary tumours of 8 types from the prospective CPTAC project (GDC STAR pipeline, log2(TPM + 1)).
- **MET500**: 437 metastatic biopsies from the University of Michigan (Robinson et al., *Nature* 2017; log2(TPM + 0.001), partly exome-capture libraries).

Each external sample is **quantile-normalised to the TCGA training distribution on its own**: its gene ranking is kept and the values are replaced by those of a typical TCGA sample. No information from the rest of the cohort or its labels is used. Genes missing from the external data (10–13% of the model's genes, due to renamed or differently annotated genes) are filled with the TCGA training median.

| Cohort | Raw values | Quantile-normalised | Top-3 (normalised) |
|---|---|---|---|
| TCGA test set (reference) | | 0.970 | 0.998 |
| **CPTAC-3**, primary tumours | 0.134 | **0.908** | 0.993 |
| **MET500**, metastases | 0.064 | **0.657** | 0.810 |

![CPTAC-3 confusion matrix](results/figures/external_cptac3.png)

- **Normalisation is essential.** On raw values the model is close to chance; matching the scale recovers almost all of the performance on CPTAC-3.
- **CPTAC-3:** every type except glioblastoma is recognised at 91–100%. The main error is glioblastoma → low-grade glioma (54 of 191), the same tissue at a different grade; without that pair accuracy would be about 95%.
- **MET500:** metastases biopsied from the liver are the worst case (44% accuracy vs 80% for lymph nodes). Breast cancer in the liver is called liver cancer 16 times, and **55 of 150 errors name the organ the biopsy was taken from**. This confirms on independent data what the SHAP analysis and the TCGA metastases suggested: the model partly reads surrounding normal tissue.
- Possible fixes: train on tumour + normal-tissue mixtures, deconvolve tumour from normal signal, or train on within-sample ranks. A normal-tissue background class was tried next and did not help (below).

Explanations in Russian: [`notebooks/03_external_validation.ipynb`](notebooks/03_external_validation.ipynb).

## Normal tissues as a background class (negative result)

Idea: add GTEx normal tissues (3,339 samples, 26 organs) as extra classes such as `NORMAL_Liver`, so organ signal has somewhere to go; at prediction time drop them and renormalise over the 32 tumour types (`src/background.py`). Design fixed before looking at results: same genes and settings for both models, genes restricted to those present in both TCGA and GTEx (15,629), GTEx normalised like external data, MET500 used only for the final comparison.

| Model | TCGA test | CPTAC-3 | MET500 | MET500 top-3 | Liver metastases called LIHC |
|---|---|---|---|---|---|
| Tumours only | 0.970 | 0.908 | **0.664** | 0.817 | 41 |
| + GTEx normal tissues | 0.972 | **0.926** | 0.629 | 0.801 | 41 |

![MET500 accuracy by biopsy site](results/figures/background_met500.png)

The normal classes are learned well (99.5% on held-out GTEx donors) and primary tumours improve slightly, but metastases get worse at every biopsy site. The reason is structural: in multinomial logistic regression, P(LIHC)/P(BRCA) = exp((w_LIHC − w_BRCA)·x) does not involve the background class at all. Liver genes still separate LIHC from BRCA in training, so a breast metastasis in the liver, which is a mixture of both, still leans towards LIHC. Training on such mixtures was tried next (below).

Explanations in Russian: [`notebooks/04_normal_background.ipynb`](notebooks/04_normal_background.ipynb).

## Training on tumour + normal-tissue mixtures

A metastasis biopsy is tumour plus the normal tissue of the host organ, so the model is shown exactly that (`src/mixtures.py`). Each TCGA training tumour gets one extra copy blended with a random GTEx normal sample in linear space, log2((1 − a)·tumour + a·normal + 1) with a ~ U(0.1, 0.6), and keeps its tumour label. Design fixed before looking at results: normal samples from GTEx training donors only, same genes and settings as the tumours-only model, MET500 used only for the final comparison.

**Check without MET500:** validation tumours blended with normal tissue from held-out GTEx donors.

![Accuracy vs share of normal tissue](results/figures/mixtures_synthetic.png)

At 60% normal tissue the usual model drops to 62% while the mixture model keeps 94%. This check is optimistic (same mixing process as training); real metastases are the actual test:

| Model | TCGA test | CPTAC-3 | MET500 | MET500 top-3 | Liver metastases called LIHC |
|---|---|---|---|---|---|
| Tumours only | 0.970 | 0.908 | 0.664 | 0.817 | 41 |
| + normal tissues as classes | 0.972 | 0.926 | 0.629 | 0.801 | 41 |
| **+ tumour/normal mixtures** | 0.970 | 0.907 | **0.696** | 0.815 | **16** |

![MET500 accuracy by biopsy site](results/figures/mixtures_met500.png)

- Liver biopsies improve most (46% → 57%), and liver metastases mistaken for liver cancer fall 2.5-fold.
- The two models disagree on 44 patients: the mixture model is right on 29, the baseline on 15 (exact McNemar p = 0.049). A real but modest gain, not a breakthrough.
- Mixtures change the training examples themselves (a breast tumour with high liver genes, labelled breast), which is what the background class could not do.
- Not tuned: the normal share and number of mixtures were set once. Tuning them should use synthetic mixtures or validation data, never MET500.

Explanations in Russian: [`notebooks/05_mixture_augmentation.ipynb`](notebooks/05_mixture_augmentation.ipynb).

## Tuning mixtures on validation, LightGBM, and blind replication on POG570

Three follow-up questions remained after stage 8 (`src/tune_mixtures.py`): (1) can we tune the mixing recipe honestly on validation data alone, (2) do non-linear trees (LightGBM) benefit from mixtures even more than a linear model, and (3) does the gain replicate on a **completely unseen metastasis cohort**?

**1. Validation-only tuning (zero test or external data).** We constructed a held-out validation benchmark by blending TCGA validation tumours with held-out GTEx donors at normal shares 20%, 40%, 60% and 75%, then quantile-normalising each mixture to the TCGA reference profile (matching what external biopsies undergo). Pre-registered selection rule: highest mean macro-F1 on normalised validation mixtures while keeping clean validation macro-F1 within 0.005 of baseline.

![Validation mixture tuning](results/figures/tune_validation_grid.png)

- **Re-normalising training mixtures helps every time:** blending in linear space compresses tails and removes zeros, whereas real biopsies are quantile-normalised after mixing. Re-applying quantile normalisation to training mixtures improved validation mixture macro-F1 by +0.015–0.020 across every configuration and slightly improved clean validation macro-F1 as well.
- **Validation winner:** normal share `a ~ U(0.1, 0.85)`, `3` mixed copies per tumour, re-normalised, `C = 0.01` (validation mixture macro-F1 **0.667 → 0.925**, clean validation macro-F1 0.939 → 0.937).

**2. Blind evaluation on POG570 + comparison with LightGBM.** Once locked on validation, five models were scored once across all cohorts, including **POG570** (Pleasance et al., *Nature Cancer* 2020; BC Cancer — 380 metastatic tumours across 22 cohorts with clean TCGA counterparts, 179 liver biopsies, never touched in stages 0–8):

| Model | TCGA test | TCGA mets (n=394) | CPTAC-3 (n=1,266) | MET500 (n=437) | POG570 (n=380, blind) | POG570 liver acc | POG570 liver → LIHC |
|---|---|---|---|---|---|---|---|
| LogReg (tumours only) | 0.970 | 0.924 | 0.908 | 0.664 | 0.613 | 0.441 | 89 |
| LogReg (+ default mix, stage 8) | 0.970 | 0.952 | 0.907 | 0.696 | 0.753 | 0.709 | 27 |
| **LogReg (+ tuned mix)** | **0.970** | **0.962** | 0.918 | 0.680 | **0.776** | **0.749** | **24** |
| LightGBM (tumours only) | 0.959 | 0.931 | 0.894 | 0.661 | 0.632 | 0.486 | 70 |
| **LightGBM (+ tuned mix)** | 0.965 | 0.921 | **0.959** | **0.716** | 0.745 | 0.654 | 42 |

![Primary tumours vs independent metastases comparison](results/figures/external_metastases_comparison.png)

![POG570 by biopsy site and real tumour purity](results/figures/pog570_by_site_and_purity.png)

- **Strong blind replication on POG570:** tuned mixtures raise Logistic Regression from **61.3% → 77.6%** (+16.3 pp, exact McNemar p = 6.4·10⁻¹⁴; 69 vs 7 disagreements), lifting liver metastases from 44.1% to 74.9% and cutting false `LIHC` calls nearly 4-fold (89 → 24). Across real genomic tumour purity bins (`TUMOUR_CONTENT`), the gain is largest at low-to-medium purity (≤40%: 43.3% → 63.3%; 41–60%: 59.3% → 76.0%; 61–80%: 62.6% → 84.3%), directly mirroring the synthetic validation curve.
- **LightGBM shines with mixture augmentation:** on pure tumours, LightGBM trails Logistic Regression everywhere; with tuned mixtures, it jumps across **every** external cohort — **CPTAC-3 89.4% → 95.9%**, **MET500 66.1% → 71.6%** (p = 0.0003, best overall on MET500), and **POG570 63.2% → 74.5%** (p = 1.8·10⁻⁸).
- **Honest trade-off between linear and tree models:** on MET500, `LightGBM + tuned mix` beats `LogReg + tuned mix` (71.6% vs 68.0%, p = 0.040; tuning LogReg from stage 8's default slightly dipped on MET500 from 69.6% to 68.0%, p = 0.265). On POG570—where nearly half of biopsies come from the liver—`LogReg + tuned mix` edges out `LightGBM + tuned mix` (77.6% vs 74.5%, p = 0.073; liver accuracy 74.9% vs 65.4%). Neither model dominates every site, and both rely on mixture augmentation to survive low-purity metastases.

Explanations in Russian: [`notebooks/06_mixture_tuning_and_pog570.ipynb`](notebooks/06_mixture_tuning_and_pog570.ipynb).

## Ensemble, probability calibration, and abstention (selective prediction)

In clinical CUP, knowing **when not to guess** on a low-purity or ambiguous biopsy is as important as top-1 accuracy (`src/ensemble.py`). We blended `LogReg + tuned mix` and `LightGBM + tuned mix` (`p = w·p_LR + (1 − w)·p_LGBM`) and fitted temperature scaling `T` **strictly on the validation mixture pool** by minimising log-loss (`w = 0.80`, `T = 1.061`), then scored once across all five cohorts:

| Cohort | LogReg tuned | LightGBM tuned | Ensemble (`w=0.8`) | Error-detection AUROC | Accuracy at `conf ≥ 0.80` (coverage) | Accuracy at `conf ≥ 0.90` (coverage) | ECE (raw → T-scaled) |
|---|---|---|---|---|---|---|---|
| TCGA test (`n=1,452`) | 0.970 | 0.965 | **0.972** | 0.929 | 0.986 (95.1%) | 0.990 (92.7%) | 0.010 → 0.009 |
| CPTAC-3 (`n=1,266`) | 0.918 | **0.959** | 0.926 | 0.880 | 0.979 (87.1%) | 0.981 (80.6%) | 0.016 → 0.023 |
| MET500 (`n=437`) | 0.680 | **0.716** | 0.689 | **0.837** | **0.891** (60.9%) | **0.907** (51.5%) | 0.112 → 0.099 |
| POG570 (`n=380`, blind) | 0.776 | 0.745 | **0.782** | **0.823** | **0.912** (60.0%) | **0.940** (52.6%) | 0.051 → 0.051 |

![Validation ensemble weight and cohort comparison](results/figures/ensemble_comparison.png)

![Selective prediction and confidence calibration](results/figures/selective_prediction_and_calibration.png)

- **Confidence cleanly separates right from wrong answers** (AUROC **0.84** on MET500, **0.82** on POG570): abstaining on the ~40% least confident biopsies lifts real-world metastasis accuracy to **89–91%**, and above 0.90 confidence the model is right **91–94%** of the time on both independent metastasis cohorts.
- **Calibration is honest on POG570 (`ECE = 0.051`)** and mildly overconfident on MET500 (`ECE = 0.112 → 0.099` after validation temperature scaling), reflecting MET500's mixed exome-capture/poly-A libraries.

Explanations in Russian: [`notebooks/07_ensemble_and_abstention.ipynb`](notebooks/07_ensemble_and_abstention.ipynb).

## Broadening external validation: international PCAWG (non-TCGA) & CCLE cell lines

To test the boundaries of generalisation without any retraining (`src/extra_cohorts.py`), we scored the cached models on two contrasting non-TCGA datasets:

- **PCAWG / ICGC non-TCGA (`n = 353`)**: strictly non-US international tumours from Australia (`OV-AU`, `PACA-AU`), Europe (`RECA-EU`), Japan (`LIRI-JP` HCC & CHOL), Germany (`MALY-DE` DLBC), and UK (`ESAD-UK`) on a TopHat+STAR FPKM-UQ pipeline — adding 4 primary cancer types absent from CPTAC-3 (`OV`, `LIHC`, `CHOL`, `DLBC/ESCA`).
- **CCLE / DepMap 2019 (`n = 827`)**: pure cancer cell lines grown in vitro across ~22 TCGA types with **0% normal organ tissue, stroma, or immune infiltrate** — the exact opposite extreme of low-purity metastasis biopsies.

| Cohort (type) | n | LogReg base | LogReg tuned mix | LightGBM tuned mix | Ensemble (`w=0.8`) | Top-3 (best) |
|---|---:|---:|---:|---:|---:|---:|
| TCGA test (primary) | 1,452 | 0.970 | 0.970 | 0.965 | **0.972** | 0.998 |
| CPTAC-3 (US primary) | 1,266 | 0.908 | 0.918 | **0.959** | 0.926 | 0.996 |
| **PCAWG non-TCGA (international primary)** | 353 | 0.898 | 0.912 | **0.935** | 0.918 | **0.983** |
| MET500 (US metastases) | 437 | 0.664 | 0.680 | **0.716** | 0.689 | 0.833 |
| POG570 (Canada metastases, blind) | 380 | 0.613 | 0.776 | 0.745 | **0.782** | 0.887 |
| **CCLE (pure cell lines in vitro)** | 827 | **0.464** | 0.415 | 0.392 | 0.428 | 0.651 |

![Grand 6-cohort benchmark and PCAWG non-TCGA breakdown](results/figures/extra_cohorts_overview.png)

![CCLE pure cancer cell lines breakdown](results/figures/ccle_cell_lines_breakdown.png)

- **PCAWG non-TCGA confirms international transfer:** `RECA-EU` (64/64), `LIRI-JP HCC` (49/49), and `MALY-DE DLBC` (41/41) score **100%**, `OV-AU` scores **98.9%** (92/93), and mixture training lifts stroma-rich `PACA-AU` from **80.0% → 93.8%** (`LightGBM + tuned mix`). Ensemble calibration stays sharp (`ECE = 0.020`, `AUROC = 0.912`, **98.6%** accuracy at `conf ≥ 0.90`).
- **CCLE exposes the bulk-tumour vs cell-culture boundary:** lineages with strong intrinsic transcription factors retain high accuracy in vitro (`DLBC 100%`, `UCEC 92%`, `BLCA 89%`, `MESO 88%`, `SKCM 86%`), while stroma-heavy or niche-dependent lineages collapse on plastic (`PAAD 0–2%`, `LUSC 18.5%`, `OV 17%`). Because mixture training adapts the classifier toward tissue-admixed clinical biopsies, it improves every clinical cohort (CPTAC-3, PCAWG, MET500, POG570) while slightly trailing baseline on stroma-free CCLE cell lines (`41.5%` vs `46.4%`, p = 0.0002).

Explanations in Russian: [`notebooks/08_pcawg_and_ccle.ipynb`](notebooks/08_pcawg_and_ccle.ipynb).

## Tumour purity regression on synthetic mixtures (negative result: shortcut learning)

Can the same TCGA + GTEx mixtures supervise a **tumour purity regressor** (`target = 1 − a`, zero real purity labels in training) to predict real genomic tumour purity on POG570 (`TUMOUR_CONTENT`, `n = 380`) and MET500 (`tc`, `n = 437`)? (`src/purity.py`)

| Model | Val `r` (synthetic) | Val MAE | TCGA vs GTEx AUROC | POG570 Spearman `ρ` (blind) | MET500 Spearman `ρ` (blind) |
|---|---:|---:|---:|---:|---:|
| Ridge (`alpha = 1000`) | 0.9978 | 0.018 | 1.0000 | +0.097 | −0.085 |
| LightGBM regressor | 0.9989 | 0.010 | 1.0000 | −0.162 | −0.125 |

![Blind tumour purity validation on POG570 and MET500](results/figures/purity_blind_validation.png)

![Predicted purity spectrum and top Ridge genes](results/figures/purity_distributions_and_genes.png)

**Why internal validation looks perfect (`r = 0.999`, `AUROC = 1.000`) while blind external evaluation collapses to zero:** inspecting the top Ridge weights immediately exposes the shortcut. Instead of proliferation or stromal genes, the top weights are **pseudogenes, ribosomal genes, and read-through transcripts** (`TMED10P1`, `FOXO3B`, `PIPSL`, `EEF1A1P9`, `RPL21`/`RPL39`, `NME1-NME2`) whose quantification differs between TCGA EB++ and GTEx Toil RSEM even after quantile normalisation. Because the regression target `1 − a` is 100% confounded with "share of TCGA pipeline vs GTEx pipeline", the regressor memorises the study batch effect. By contrast, in our 32-class tissue-of-origin classifier (stages 8–10), the TCGA-vs-GTEx batch shift is orthogonal to the 32 cancer-type labels, so mixture augmentation works there while failing as purity supervision.

Explanations in Russian: [`notebooks/09_purity_shortcut_trap.ipynb`](notebooks/09_purity_shortcut_trap.ipynb).

## A data trap: platform-dependent missing genes

The first version dropped every gene with any missing value and lost about 4,000 genes, including well-known markers. A closer look showed two different groups:

- **~3,000 genes are missing in 5–20% of samples, all from a few batches** (stomach, endometrium, ovary, oesophagus, colon, rectum) measured on a different platform version. Filling these gaps would let the model learn "value missing → stomach", i.e. recognise the batch instead of the tumour. They are excluded. The cost: lung markers NKX2-1 and SFTPC, glioma marker OLIG2 and melanoma marker TYR are lost.
- **~1,100 genes have rare gaps** (under 1% of samples, 27 stomach tumours). They are kept and filled with the training median inside the model pipeline.

## How leakage is avoided

- **One primary tumour per patient**, so no patient can be in both training and test data.
- **Stratified 70/15/15 split** of patients; every cancer type, even the smallest (36 tumours), reaches the test set.
- **Gene filtering uses training samples only** (`src/prepare.py`), and gene selection and scaling live inside scikit-learn pipelines, so they are fitted on training data and only applied to validation and test data.
- **Model choice on the validation set; the test set is scored once**, at the end.
- These rules are covered by unit tests (`tests/`).

## Data

[TCGA Pan-Cancer Atlas](https://gdc.cancer.gov/about-data/publications/pancanatlas) via [UCSC Xena](https://xenabrowser.net/datapages/?cohort=TCGA%20PanCanAtlas): batch-corrected RNA-seq (EB++, log2), sample annotations and the TCGA Clinical Data Resource (Liu et al., *Cell* 2018).

- 9,676 primary solid tumours from 32 cancer types; 17,456 genes after filtering.
- 394 metastases are kept aside for the robustness test.
- Normal tissues: [GTEx](https://gtexportal.org/) via the UCSC Toil Xena hub (RSEM normalised counts).
- External cohorts: [CPTAC-3](https://proteomics.cancer.gov/programs/cptac) (via the GDC Xena hub), [PCAWG / ICGC non-TCGA](https://xenabrowser.net/datapages/?hub=https://pcawg.xenahubs.net/) (via the PCAWG Xena hub), [MET500](https://met500.path.med.umich.edu/) (via the UCSC public Xena hub), [POG570](https://www.bcgsc.ca/downloads/POG570/) (BC Cancer Personalized OncoGenomics; Pleasance et al., *Nature Cancer* 2020), and [CCLE / DepMap 2019](https://www.cbioportal.org/study/summary?id=ccle_broad_2019) (Broad Institute via cBioPortal).
- Acute myeloid leukaemia (LAML) is not included: it is a blood cancer with no solid primary tumour sample.

Data is downloaded by a script and never committed.

## Run it

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.download          # ~335 MB from UCSC Xena, resumable
python -m src.prepare           # ~1 min
python -m src.train             # ~2–3 min
python -m src.interpret         # SHAP top genes and marker check
python -m src.robustness        # metastases, unseen sites, gene budget (~15 min)
python -m src.external          # CPTAC-3 and MET500 (downloads ~950 MB)
python -m src.background        # GTEx background-class experiment (downloads ~670 MB)
python -m src.mixtures          # tumour/normal mixture augmentation
python -m src.tune_mixtures     # validation tuning, LightGBM, and POG570 (~34 MB download)
python -m src.ensemble          # LogReg + LightGBM ensemble, calibration, and abstention
python -m src.extra_cohorts     # PCAWG non-TCGA and CCLE cell lines (~1.2 GB download)
python -m src.purity            # tumour purity shortcut-learning check (negative result)
python -m pytest -q tests
streamlit run app.py            # interactive local demo app
```

## Ask the model about one tumour

After `src.train`, `src.predict` shows the true type, the model's top three guesses and the genes behind the answer (push = the gene's exact SHAP value for that class):

```bash
python -m src.predict                         # one random tumour from the test set
python -m src.predict --random 3              # three random test tumours
python -m src.predict --split metastasis      # a random metastasis
python -m src.predict TCGA-IC-A6RE-01         # a specific tumour by its TCGA id
```

```
Tumour TCGA-IC-A6RE-01 (test set: the model has never seen it)
True type: ESCA  Esophageal carcinoma

Model's top 3 guesses:
  1. STAD  Stomach adenocarcinoma                         50.2%
  2. ESCA  Esophageal carcinoma                           49.7%  <- correct
  3. COAD  Colon adenocarcinoma                            0.1%

WRONG: the top guess is not the true type. The true type is guess #2.

Genes that pushed the model towards STAD (push > 0 = towards STAD):
  gene          push   expression vs average
  MUC6          +0.19    +3.8 SD
  PGA4          +0.18    +2.5 SD
  PGA3          +0.14    +2.0 SD
  ...
```

A near tie between stomach and oesophagus, decided by gastric-gland genes (pepsinogens, MUC6): plausibly an adenocarcinoma near the gastro-oesophageal junction. When the model is wrong, the genes for the true type are listed too.

## Project structure

```
src/download.py     fetch TCGA files (resumes dropped downloads, checks sizes)
src/prepare.py      barcodes, sample selection, leakage-free split, gene filtering
src/models.py       pipelines (top-variance genes → scaling → classifier) and metrics
src/train.py        model comparison, single test evaluation, figures
src/interpret.py    per-gene contributions (exact SHAP), known-marker check
src/robustness.py   metastases, unseen collection sites, gene budget
src/external.py     independent cohorts: gene-id mapping, per-sample quantile normalisation
src/background.py   GTEx normal tissues as background classes, compared on all cohorts
src/mixtures.py     training on tumour/normal mixtures, synthetic check, paired test on MET500
src/tune_mixtures.py validation tuning of mixtures, LightGBM comparison, blind POG570 cohort
src/ensemble.py     LogReg + LightGBM ensemble, temperature scaling, selective prediction
src/extra_cohorts.py external validation on PCAWG non-TCGA and CCLE cell lines
src/purity.py       tumour purity regression on synthetic mixtures (negative result)
src/predict.py      one tumour: true type, top-3 guesses, genes behind the answer
app.py              interactive Streamlit demo (explore TCGA tumours, upload CSV/TSV, benchmarks)
notebooks/          exploration with explanations
results/            metrics.json, per-class report, figures
tests/              unit tests on synthetic data, run by GitHub Actions
```

## Roadmap

- [x] Data download and leakage-free preparation
- [x] Exploration: class balance, UMAP, collection-site signal
- [x] Baseline models: logistic regression, LightGBM; honest test evaluation
- [x] SHAP interpretation: does the model recover known tissue markers?
- [x] Robustness: TCGA metastases, held-out collection sites
- [x] How few genes are enough for 90% of the performance
- [x] External validation on independent data (CPTAC-3, MET500)
- [x] Normal-tissue background class (did not help on metastases)
- [x] Tumour + normal-tissue mixture augmentation (MET500 +3 points, p = 0.049)
- [x] Tune the mixing on validation data; try it with LightGBM and other metastasis cohorts (POG570: LogReg 61.3% → 77.6%, p = 6.4·10⁻¹⁴; LightGBM MET500 71.6%, CPTAC-3 95.9%)
- [x] Small demo app (`streamlit run app.py`)

## Limitations

This is a learning and research project, **not a diagnostic tool**. TCGA tumours are high-quality research samples; real clinical samples are noisier, and accuracy on metastases is lower than on primary tumours (92% vs 97%), and on independent metastases (MET500) it drops to 66%, mostly because of normal tissue from the biopsy site.

## Credits

Built with the help of [Claude Code](https://claude.com/claude-code) and Antigravity.

The POG570 validation results are based on data generated by the BC Cancer Personalized OncoGenomics (POG) program (Pleasance et al., *Nature Cancer* 2020, [doi:10.1038/s43018-020-0050-6](https://doi.org/10.1038/s43018-020-0050-6)), supported by the BC Cancer Foundation, Genome British Columbia (project B20POG), Genome Canada, Canada Foundation for Innovation, and the BC Knowledge Development Fund, and maintained by the BC Cancer Genome Sciences Centre.

## License

[MIT](LICENSE)
