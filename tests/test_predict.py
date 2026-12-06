"""Tests for the single-tumour report on a synthetic two-marker model."""
import numpy as np
import pandas as pd
import pytest

from src.models import logistic_pipeline
from src.predict import (
    describe,
    explain,
    parse_expression_table,
    predict_with_abstention,
    prepare_external_vector,
    top_guesses,
)


def fitted_model():
    rng = np.random.default_rng(5)
    y = np.repeat(["LIHC", "THCA", "BRCA"], 40)
    X = rng.normal(size=(120, 5))
    X[y == "LIHC", 0] += 4   # ALB marks liver
    X[y == "THCA", 1] += 4   # TG marks thyroid
    genes = np.array(["ALB", "TG", "NOISE1", "NOISE2", "NOISE3"])
    return logistic_pipeline(k=5, C=1.0).fit(X, y), X, y, genes


def test_top_guesses_are_sorted_and_cut_to_k():
    out = top_guesses(np.array([0.1, 0.6, 0.05, 0.25]), np.array(["A", "B", "C", "D"]), k=3)
    assert out == [("B", 0.6), ("D", 0.25), ("A", 0.1)]


def test_explain_puts_the_marker_first_and_flags_it():
    model, X, y, genes = fitted_model()
    liver = X[np.argmax(np.where(y == "LIHC", X[:, 0], -np.inf))]   # the clearest liver sample
    table = explain(model, liver, genes, "LIHC", n=3)
    assert table.gene.iloc[0] == "ALB" and table.known_marker.iloc[0]
    assert table.push.is_monotonic_decreasing
    # z is the gene's standardised expression: clearly above average for a liver marker in a liver sample.
    assert table.z.iloc[0] > 1


def test_describe_reports_the_true_type_and_the_verdict():
    model, X, y, genes = fitted_model()
    i = np.argmax(np.where(y == "THCA", X[:, 1], -np.inf))         # the clearest thyroid sample
    text = describe("S1", "test", "THCA", model, X[i], genes, n_genes=3)
    assert "True type: THCA" in text and "RIGHT" in text and "<- correct" in text and "TG" in text
    # Claiming the wrong truth flips the verdict and adds an explanation for the claimed type.
    text = describe("S1", "test", "LIHC", model, X[i], genes, n_genes=3)
    assert "WRONG" in text and "towards LIHC" in text


def test_parse_expression_table_handles_tall_wide_and_rejects_unknown():
    genes = np.array(["ALB", "TG", "MLANA"])
    tall = pd.DataFrame({"gene": ["ALB", "TG", "UNKNOWN"], "tumour_A": [10.0, 2.0, 5.0]})
    out_tall = parse_expression_table(tall, genes)
    assert list(out_tall.index) == ["tumour_A"] and out_tall.loc["tumour_A", "ALB"] == 10.0

    wide = pd.DataFrame({"sample_id": ["S1", "S2"], "ALB": [9.0, 1.0], "MLANA": [0.5, 8.0]})
    out_wide = parse_expression_table(wide, genes)
    assert list(out_wide.index) == ["S1", "S2"] and out_wide.loc["S2", "MLANA"] == 8.0

    with pytest.raises(ValueError, match="No gene symbols matched"):
        parse_expression_table(pd.DataFrame({"foo": ["X1"], "bar": [1.0]}), genes)


def test_prepare_external_vector_aligns_and_quantile_normalises():
    genes = np.array(["ALB", "TG", "MLANA", "ESR1"])
    sample = pd.Series({"ALB": 500.0, "TG": 10.0, "MLANA": 100.0})
    ref = np.array([0.0, 4.0, 8.0, 12.0], dtype=np.float32)

    raw, n_present = prepare_external_vector(sample, genes, ref_profile=None)
    assert n_present == 3 and np.isnan(raw[3]) and raw[0] == 500.0

    norm, n_present2 = prepare_external_vector(sample, genes, ref_profile=ref)
    assert n_present2 == 3 and np.isnan(norm[3])
    # Rank order preserved (TG < MLANA < ALB) and mapped onto the reference scale [0, 12].
    assert norm[1] < norm[2] < norm[0] and np.isclose(norm[1], 0.0) and np.isclose(norm[0], 12.0)


def test_predict_with_abstention_flags_low_confidence():
    classes = np.array(["BRCA", "LIHC", "LUAD"])
    out_abstain = predict_with_abstention(np.array([0.62, 0.28, 0.10]), classes, threshold=0.80)
    assert out_abstain["prediction"] == "BRCA" and out_abstain["abstained"] is True

    out_call = predict_with_abstention(np.array([0.91, 0.06, 0.03]), classes, threshold=0.80)
    assert out_call["prediction"] == "BRCA" and out_call["abstained"] is False


