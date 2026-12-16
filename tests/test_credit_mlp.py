"""
test_credit_mlp.py — Tests for credit_mlp.py

Usage:
    pytest tests/test_credit_mlp.py
"""

import numpy as np
import pytest
import torch
from credit_mlp import (
    build_mlp,
    choose_threshold,
    evaluate_at_threshold,
    expected_cost,
    load_credit_model,
    predict_proba,
    prepare_data,
    save_credit_model,
    train_mlp,
)
from sklearn.metrics import roc_auc_score
from utils import CREDIT_FEATURES


@pytest.fixture(scope="module")
def prepared(credit_data):
    return prepare_data(*credit_data)


@pytest.fixture(scope="module")
def trained(credit_mlp):
    return credit_mlp[0]


# Data preparation


def test_scaler_is_fit_on_train_only(prepared):
    X_train, _, X_val, _, _, _, scaler = prepared
    np.testing.assert_allclose(X_train.mean(axis=0), 0, atol=1e-6)
    assert scaler.n_samples_seen_ == len(X_train)
    assert X_val.shape[1] == len(CREDIT_FEATURES)


# Model


def test_input_and_output_shape(prepared):
    X_train = prepared[0]
    mlp = build_mlp(X_train.shape[1])
    out = mlp(torch.as_tensor(X_train[:5], dtype=torch.float32))
    assert out.shape == (5,)


def test_outputs_probabilities(prepared):
    X_test = prepared[4]
    proba = predict_proba(build_mlp(X_test.shape[1]), X_test)
    assert proba.shape == (len(X_test),)
    assert ((proba >= 0) & (proba <= 1)).all(), proba


def test_trained_model_ranks_defaults_on_val(trained, prepared):
    _, _, X_val, y_val, _, _, _ = prepared
    auc = roc_auc_score(y_val, predict_proba(trained, X_val))
    assert auc > 0.75, f"val AUC={auc:.3f}"


def test_training_is_reproducible(prepared):
    X_train, y_train, X_val, y_val, X_test, _, _ = prepared
    a, _ = train_mlp(X_train, y_train, X_val, y_val, epochs=3)
    b, _ = train_mlp(X_train, y_train, X_val, y_val, epochs=3)
    np.testing.assert_allclose(predict_proba(a, X_test), predict_proba(b, X_test))


# Decision threshold


def test_expected_cost_counts_each_error():
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([0, 0, 1, 0])  # two approved defaults, one rejected good customer
    assert expected_cost(y_true, y_pred, 5.0, 1.0) == pytest.approx((2 * 5 + 1) / 4)


def test_threshold_is_cost_optimal_against_brute_force():
    rng = np.random.default_rng(0)
    for cost_fn, cost_fp in [(5.0, 1.0), (1.0, 1.0), (1.0, 4.0), (10.0, 1.0)]:
        y_true = rng.integers(0, 2, 200)
        y_proba = np.clip(0.3 * y_true + rng.uniform(0, 0.7, 200), 0, 1)
        t = choose_threshold(y_true, y_proba, cost_fn, cost_fp)
        best = min(
            expected_cost(y_true, (y_proba >= c).astype(int), cost_fn, cost_fp)
            for c in np.linspace(0, 1.01, 1001)
        )
        got = expected_cost(y_true, (y_proba >= t).astype(int), cost_fn, cost_fp)
        assert got <= best + 1e-12, f"costs {cost_fn}:{cost_fp}: {got} > {best}"


def test_expensive_defaults_lower_the_threshold():
    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 2, 300)
    y_proba = np.clip(0.4 * y_true + rng.uniform(0, 0.6, 300), 0, 1)
    assert choose_threshold(y_true, y_proba, 10.0, 1.0) <= choose_threshold(
        y_true, y_proba, 1.0, 10.0
    )


def test_no_defaults_approves_everyone():
    y_proba = np.array([0.2, 0.5, 0.9])
    t = choose_threshold(np.zeros(3, dtype=int), y_proba)
    assert (y_proba < t).all()


# Persistence


def test_save_and_load_roundtrip(trained, prepared, tmp_path):
    X_test, scaler = prepared[4], prepared[6]
    save_credit_model(trained, scaler, 0.42, tmp_path)
    model, loaded_scaler, threshold = load_credit_model(tmp_path)
    assert threshold == 0.42
    np.testing.assert_allclose(
        predict_proba(model, X_test), predict_proba(trained, X_test), rtol=1e-6
    )
    np.testing.assert_allclose(loaded_scaler.mean_, scaler.mean_)


def test_load_returns_none_when_missing(tmp_path):
    assert load_credit_model(tmp_path) is None


# Evaluation helpers


def test_threshold_05():
    y_true = np.array([0, 0, 1, 1, 1])
    y_proba = np.array([0.1, 0.4, 0.6, 0.8, 0.3])
    y_pred, _ = evaluate_at_threshold(y_true, y_proba, 0.5)
    np.testing.assert_array_equal(y_pred, [0, 0, 1, 1, 0])


def test_perfect_predictions_f1_is_1():
    _, f1 = evaluate_at_threshold(
        np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]), 0.5
    )
    assert f1 == 1.0
