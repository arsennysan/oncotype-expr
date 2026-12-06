"""Unit tests for ensemble blending, temperature scaling, calibration, and selective prediction."""
import numpy as np

from src.ensemble import (
    blend_proba,
    calibration_stats,
    fit_temperature,
    select_blend_weight,
    selective_stats,
    temperature_scale,
)


def test_blend_proba_interpolates_and_sums_to_one():
    p_a = np.array([[0.8, 0.2], [0.1, 0.9]])
    p_b = np.array([[0.2, 0.8], [0.3, 0.7]])
    mid = blend_proba(p_a, p_b, 0.5)
    assert np.allclose(mid, [[0.5, 0.5], [0.2, 0.8]])
    assert np.allclose(mid.sum(axis=1), 1.0)


def test_temperature_scaling_preserves_argmax_and_reduces_overconfidence():
    classes = np.array(["A", "B"])
    # Overconfident probabilities: 99% confident, but wrong on 2 of 6 samples.
    proba = np.array([[0.99, 0.01]] * 6)
    y = np.array(["A", "A", "A", "A", "B", "B"])
    T = fit_temperature(proba, y, classes)
    assert T > 1.5
    cal = temperature_scale(proba, T)
    assert np.array_equal(proba.argmax(axis=1), cal.argmax(axis=1))
    assert cal[0, 0] < proba[0, 0] and np.allclose(cal.sum(axis=1), 1.0)


def test_select_blend_weight_picks_better_calibrated_mixture():
    classes = np.array(["A", "B"])
    y = np.array(["A", "A", "B", "B"])
    p_a = np.array([[0.9, 0.1], [0.4, 0.6], [0.1, 0.9], [0.6, 0.4]])
    p_b = np.array([[0.4, 0.6], [0.9, 0.1], [0.6, 0.4], [0.1, 0.9]])
    w, rows = select_blend_weight(p_a, p_b, y, classes, weights=(0.0, 0.5, 1.0))
    assert w == 0.5 and len(rows) == 3


def test_calibration_and_selective_stats_behave_monotonically():
    classes = np.array(["A", "B"])
    proba = np.array([
        [0.95, 0.05],  # right, high conf
        [0.90, 0.10],  # right, high conf
        [0.60, 0.40],  # wrong, low conf
        [0.55, 0.45],  # wrong, low conf
    ])
    allowed = [{"A"}, {"A"}, {"B"}, {"B"}]
    cal = calibration_stats(proba, classes, allowed, n_bins=5)
    assert cal["accuracy"] == 0.5 and cal["ece"] > 0.2
    sel = selective_stats(proba, classes, allowed, coverages=(0.5, 1.0), thresholds=(0.8,))
    assert sel["error_detection_auroc"] == 1.0
    assert sel["by_coverage"][0]["accuracy"] == 1.0 and sel["by_coverage"][1]["accuracy"] == 0.5
    assert sel["by_threshold"][0]["coverage"] == 0.5 and sel["by_threshold"][0]["accuracy"] == 1.0
