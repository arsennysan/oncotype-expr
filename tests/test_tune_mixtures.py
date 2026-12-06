"""Unit tests for validation mixture tuning, fast quantile normalisation, and POG570 mapping."""
import numpy as np

from src.external import quantile_to_reference, reference_profile
from src.models import logistic_pipeline
from src.tune_mixtures import (
    build_mixed_training,
    fast_quantile_to_reference,
    make_validation_mixtures,
    map_pog570_type,
    score_validation,
    select_best_config,
)


def test_fast_quantile_matches_external_quantile_normalisation():
    rng = np.random.default_rng(7)
    ref = reference_profile(rng.uniform(0, 12, size=(10, 20)).astype(np.float32))
    X = rng.uniform(-5, 50, size=(6, 20)).astype(np.float32)
    X[2, :4] = 3.0  # include ties
    expected = quantile_to_reference(X, ref)
    actual = fast_quantile_to_reference(X, ref)
    assert np.allclose(actual, expected, atol=1e-5)


def test_build_mixed_training_stacks_copies_and_optional_renorm():
    rng = np.random.default_rng(0)
    Xtr = rng.uniform(0, 10, size=(20, 12)).astype(np.float32)
    ytr = np.array(["BRCA"] * 10 + ["LIHC"] * 10)
    normals = rng.uniform(0, 10, size=(6, 12)).astype(np.float32)
    ref = reference_profile(Xtr)

    X_raw, y_raw = build_mixed_training(Xtr, Xtr, ytr, normals, np.random.default_rng(1), 0.1, 0.7, copies=2, ref=None)
    assert X_raw.shape == (60, 12) and y_raw.tolist() == list(ytr) * 3
    assert np.allclose(X_raw[:20], Xtr)

    X_rn, y_rn = build_mixed_training(Xtr, Xtr, ytr, normals, np.random.default_rng(1), 0.1, 0.7, copies=2, ref=ref)
    assert X_rn.shape == (60, 12) and y_rn.tolist() == list(ytr) * 3
    # Every re-normalised mixed row matches the sorted TCGA reference profile.
    assert np.allclose(np.sort(X_rn[20:], axis=1), ref[None, :], atol=1e-4)


def test_select_best_config_enforces_clean_validation_floor():
    candidates = [
        {"name": "too_noisy", "val": {"clean_macro_f1": 0.930, "mix_mean_macro_f1": 0.960}},
        {"name": "balanced", "val": {"clean_macro_f1": 0.941, "mix_mean_macro_f1": 0.910}},
        {"name": "conservative", "val": {"clean_macro_f1": 0.945, "mix_mean_macro_f1": 0.890}},
    ]
    chosen = select_best_config(candidates, baseline_clean_f1=0.944, max_clean_drop=0.005)
    assert chosen["name"] == "balanced"


def test_pog570_type_mapping_separates_histologies_and_drops_non_tcga():
    assert map_pog570_type("BRCA", "Breast Invasive Ductal Carcinoma ") == {"BRCA"}
    assert map_pog570_type("COLO", "Colorectal Adenocarcinoma") == {"COAD", "READ"}
    assert map_pog570_type("COLO", "Anal Squamous Cell Carcinoma") is None
    assert map_pog570_type("COLO", "High-Grade Neuroendocrine Carcinoma of the Colon and Rectum") is None
    assert map_pog570_type("UCEC", "Uterine Endometrioid Carcinoma") == {"UCEC"}
    assert map_pog570_type("UCEC", "Uterine Carcinosarcoma/Uterine Malignant Mixed Mullerian Tumor") == {"UCS"}
    assert map_pog570_type("LUNG", "Lung Adenocarcinoma") == {"LUAD"}
    assert map_pog570_type("LUNG", "Pleural Mesothelioma") == {"MESO"}
    assert map_pog570_type("LUNG", "Small Cell Lung Cancer") is None
    assert map_pog570_type("PANC", "Pancreatic Adenocarcinoma") == {"PAAD"}
    assert map_pog570_type("PANC", "Pancreatic Neuroendocrine Tumor") is None
    assert map_pog570_type("STAD", "Stomach Adenocarcinoma") == {"STAD"}
    assert map_pog570_type("STAD", "Gastrointestinal Stromal Tumor") is None
    assert map_pog570_type("BCC", "Basal Cell Carcinoma") is None
    assert map_pog570_type("MISC", "Other Uterine Tumor") is None


def test_validation_mixture_benchmark_and_scoring_are_deterministic():
    rng = np.random.default_rng(11)
    y = np.repeat(["BRCA", "LIHC", "LUAD"], 12)
    X = rng.uniform(1, 5, size=(36, 10)).astype(np.float32)
    X[y == "BRCA", 0] += 5
    X[y == "LIHC", 1] += 5
    X[y == "LUAD", 2] += 5
    normals = rng.uniform(1, 5, size=(8, 10)).astype(np.float32)
    ref = reference_profile(X)

    vm1 = make_validation_mixtures(X, normals, ref, fractions=(0.2, 0.6), seed=99)
    vm2 = make_validation_mixtures(X, normals, ref, fractions=(0.2, 0.6), seed=99)
    assert np.allclose(vm1[0.2], vm2[0.2]) and np.allclose(vm1[0.6], vm2[0.6])
    # Each validation mixture row is quantile-normalised to the reference profile.
    assert np.allclose(np.sort(vm1[0.6], axis=1), ref[None, :], atol=1e-4)

    pipe = logistic_pipeline(k=10, C=1.0).fit(X, y)
    res = score_validation(pipe, X, y, vm1)
    assert set(res["by_fraction"]) == {"0.2", "0.6"}
    assert 0.0 <= res["mix_mean_macro_f1"] <= 1.0 and res["clean_macro_f1"] > 0.9

