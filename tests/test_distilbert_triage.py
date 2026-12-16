"""
test_distilbert_triage.py — Tests for triage_distilbert.py

Usage:
    pytest tests/test_distilbert_triage.py
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import LabelEncoder
from triage_distilbert import (
    accuracy_by_confidence,
    compute_hf_metrics,
    evaluate_distilbert,
    predict_intents,
    prepare_datasets,
)

# Tests for compute_hf_metrics


def test_partial_correct():
    logits = np.array(
        [
            [2.0, 0.1, 0.1],  # predicts class 0 ✓
            [0.1, 2.0, 0.1],  # predicts class 1 ✓
            [0.1, 0.1, 2.0],  # predicts class 2 ✓
            [2.0, 0.1, 0.1],  # predicts class 0 ✗ (true=1)
        ]
    )
    metrics = compute_hf_metrics((logits, np.array([0, 1, 2, 1])))
    assert isinstance(metrics, dict)
    assert "macro_f1" in metrics
    assert metrics["accuracy"] == 0.75


def test_perfect_predictions():
    logits = np.array([[5, 0, 0], [0, 5, 0], [0, 0, 5]])
    metrics = compute_hf_metrics((logits, np.array([0, 1, 2])))
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0


def test_all_wrong():
    logits = np.array([[0, 5, 0], [0, 0, 5], [5, 0, 0]])
    metrics = compute_hf_metrics((logits, np.array([0, 1, 2])))
    assert metrics["accuracy"] == 0.0


def test_negative_logits():
    logits = np.array([[-1.0, -2.0], [-3.0, -1.0]])
    metrics = compute_hf_metrics((logits, np.array([0, 1])))
    assert metrics["accuracy"] == 1.0


# Tests for prepare_datasets


@pytest.fixture
def mini_data():
    train_mini = pd.DataFrame(
        {
            "instruction": [
                "activate my card",
                "block my card",
                "check balance",
                "get password",
            ],
            "intent": ["activate_card", "block_card", "activate_card", "block_card"],
        }
    )
    val_mini = pd.DataFrame(
        {
            "instruction": ["new card please", "cancel card"],
            "intent": ["activate_card", "block_card"],
        }
    )
    le = LabelEncoder()
    le.fit(["activate_card", "block_card"])
    train_ds, val_ds = prepare_datasets(train_mini, val_mini, le)
    return train_mini, train_ds, val_ds


def test_dataset_sizes(mini_data):
    _, train_ds, val_ds = mini_data
    assert len(train_ds) == 4
    assert len(val_ds) == 2


def test_dataset_columns(mini_data):
    _, train_ds, _ = mini_data
    assert "text" in train_ds.column_names
    assert "label" in train_ds.column_names
    assert "instruction" not in train_ds.column_names


def test_labels_encoded(mini_data):
    _, train_ds, _ = mini_data
    labels = [train_ds[i]["label"] for i in range(len(train_ds))]
    assert all(isinstance(l, int) for l in labels)
    assert set(labels) == {0, 1}


def test_text_preserved(mini_data):
    _, train_ds, _ = mini_data
    texts = [train_ds[i]["text"] for i in range(len(train_ds))]
    assert "activate my card" in texts


def test_original_dataframe_not_modified(mini_data):
    train_mini, _, _ = mini_data
    assert "label" not in train_mini.columns


# Tests for evaluate_distilbert: a tiny random DistilBERT, so the trained weights aren't needed

INTENTS = ["activate_card", "block_card", "find_ATM"]


@pytest.fixture(scope="module")
def tiny_model():
    import torch
    from transformers import (
        AutoTokenizer,
        DistilBertConfig,
        DistilBertForSequenceClassification,
    )
    from triage_distilbert import MODEL_NAME
    from utils import MODELS_DIR

    # Only the tokenizer is needed, and it is the same before and after fine-tuning:
    # use the trained one if Part C has run, the base one (downloaded once) otherwise.
    trained = MODELS_DIR / "distilbert_triage"
    tokenizer = AutoTokenizer.from_pretrained(
        str(trained) if (trained / "tokenizer.json").exists() else MODEL_NAME
    )
    config = DistilBertConfig(
        vocab_size=tokenizer.vocab_size,
        dim=32,
        hidden_dim=64,
        n_layers=1,
        n_heads=2,
        num_labels=len(INTENTS),
        id2label=dict(enumerate(INTENTS)),
        label2id={l: i for i, l in enumerate(INTENTS)},
    )
    torch.manual_seed(0)
    return DistilBertForSequenceClassification(config), tokenizer


@pytest.fixture(scope="module")
def evaluated(tiny_model):
    df = pd.DataFrame(
        {
            "instruction": [
                "activate my card",
                "block my card now",
                "where is an ATM",
                "hello",
            ],
            "intent": ["activate_card", "block_card", "find_ATM", "activate_card"],
        }
    )
    results, latency = evaluate_distilbert(*tiny_model, df)
    return df, results, latency


def test_evaluate_adds_prediction_columns(evaluated):
    df, results, latency = evaluated
    assert len(results) == len(df)
    assert {"pred_intent", "confidence", "is_correct"} <= set(results.columns)
    assert set(results["pred_intent"]) <= set(INTENTS)
    assert latency > 0
    assert "pred_intent" not in df.columns


def test_confidence_is_the_top_softmax_probability(evaluated, tiny_model):
    import torch

    model, tokenizer = tiny_model
    _, results, _ = evaluated
    batch = tokenizer(list(results["instruction"]), padding=True, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**batch).logits, dim=-1).numpy()
    np.testing.assert_allclose(results["confidence"], probs.max(axis=1), rtol=1e-5)
    assert (results["confidence"] >= 1 / len(INTENTS) - 1e-6).all()


def test_is_correct_compares_prediction_and_intent(evaluated):
    _, results, _ = evaluated
    assert (
        results["is_correct"] == (results["pred_intent"] == results["intent"])
    ).all()


def test_batches_give_the_same_predictions(tiny_model):
    texts = [
        "activate my card",
        "block my card now",
        "where is an ATM",
        "hello",
        "lost card",
    ]
    one = predict_intents(*tiny_model, texts, batch_size=2)
    all_at_once = predict_intents(*tiny_model, texts, batch_size=64)
    assert one[0] == all_at_once[0]
    np.testing.assert_allclose(one[1], all_at_once[1], rtol=1e-5)


# Tests for accuracy_by_confidence


def test_bins_count_and_accuracy():
    conf = [0.10, 0.35, 0.39, 0.40, 0.45, 0.95, 1.00]
    correct = [False, False, True, True, True, True, False]
    table = accuracy_by_confidence(conf, correct, bins=[0.0, 0.4, 0.5, 1.0])
    assert table["bin"].tolist() == ["[0.00, 0.40)", "[0.40, 0.50)", "[0.50, 1.00]"]
    assert table["n"].tolist() == [3, 2, 2]
    np.testing.assert_allclose(table["accuracy"], [1 / 3, 1.0, 0.5])


def test_threshold_value_falls_in_the_upper_bin():
    """The router sends confidence < 0.40 to a human, so 0.40 itself is auto-routed."""
    table = accuracy_by_confidence([0.40], [True], bins=[0.0, 0.4, 1.0])
    assert table["n"].tolist() == [0, 1]


def test_empty_bin_has_nan_accuracy():
    table = accuracy_by_confidence([0.95], [True], bins=[0.0, 0.5, 1.0])
    assert table["n"].tolist() == [0, 1]
    assert np.isnan(table["accuracy"][0])
