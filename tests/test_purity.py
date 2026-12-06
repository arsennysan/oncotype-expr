"""Unit tests for synthetic purity dataset builder, Ridge purity pipeline, and purity metrics."""
import numpy as np

from src.external import reference_profile
from src.purity import build_purity_dataset, purity_metrics, ridge_purity_pipeline, top_purity_genes


def test_build_purity_dataset_assigns_expected_targets_and_renormalises():
    rng = np.random.default_rng(3)
    X_t = rng.uniform(2, 10, size=(12, 8)).astype(np.float32)
    X_n = rng.uniform(0, 6, size=(5, 8)).astype(np.float32)
    ref = reference_profile(X_t)

    X, y = build_purity_dataset(X_t, X_t, X_n, ref, np.random.default_rng(4), copies=2, low=0.1, high=0.9)
    assert X.shape == (12 * 3 + 5, 8)
    assert np.all(y[:12] == 1.0)
    assert np.all((y[12:36] >= 0.1 - 1e-5) & (y[12:36] <= 0.9 + 1e-5))
    assert np.all(y[36:] == 0.0)
    assert np.allclose(np.sort(X[12:36], axis=1), ref[None, :], atol=1e-4)


def test_ridge_purity_pipeline_learns_monotonic_purity_and_reports_genes():
    rng = np.random.default_rng(9)
    X_t = rng.normal(2.0, 0.3, size=(40, 20)).astype(np.float32)
    X_t[:, :5] += np.array([8.0, 7.0, 6.0, 5.0, 4.0], dtype=np.float32)  # tumour genes
    X_n = rng.normal(2.0, 0.3, size=(20, 20)).astype(np.float32)
    X_n[:, 5:10] += np.array([8.0, 7.0, 6.0, 5.0, 4.0], dtype=np.float32)  # normal genes
    ref = reference_profile(X_t)

    X, y = build_purity_dataset(X_t, X_t, X_n, ref, np.random.default_rng(10), copies=2)
    pipe = ridge_purity_pipeline(k=20, alpha=10.0).fit(X, y)
    m = purity_metrics(y, pipe.predict(X))
    assert m["spearman_rho"] > 0.85 and m["mae"] < 0.15

    genes = np.array([f"TUM{i}" for i in range(5)] + [f"NORM{i}" for i in range(5)] + [f"G{i}" for i in range(10)])
    top = top_purity_genes(pipe, genes, n=3)
    assert top["positive_tumour"][0]["gene"].startswith("TUM")
    assert top["negative_normal"][0]["gene"].startswith("NORM")
