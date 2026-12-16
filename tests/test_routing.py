"""
test_routing.py — Tests for routing_and_eval.py

Tests the 3-path routing logic, extract_amount, and evaluate_credit.
Uses monkey-patching to avoid loading DistilBERT and Qwen.

Usage:
    pytest tests/test_routing.py
"""

import numpy as np
import pytest
import routing_and_eval as router

# Tests for extract_amount


@pytest.mark.parametrize(
    "query, expected",
    [
        ("I want a loan of $8,000.00", 8000.0),
        ("Loan for $5000 please", 5000.0),
        ("I need $1,000,000 for a building", 1000000.0),
        ("I want a loan please", 10000.0),  # no amount -> default
        ("I need 50000 dollars for a car", 50000.0),
    ],
)
def test_extract_amount(query, expected):
    assert router.extract_amount(query) == expected


# Tests for evaluate_credit


def test_over_cap_loan_goes_to_branch():
    result = router.evaluate_credit("I want a $1,000,000 loan")
    assert "branch" in result["decision"].lower(), result["decision"]
    assert result["amount"] == 1000000.0


def test_evaluate_credit_keys():
    result = router.evaluate_credit("I want a $1,000,000 loan")
    assert {"amount", "risk_score", "decision"} <= set(result)


# Tests for route(): predict_intent is mocked, and so is Qwen


@pytest.fixture
def mock_intent(monkeypatch):
    """Make predict_intent return a fixed (intent, confidence)."""

    def _set(intent, confidence):
        monkeypatch.setattr(
            router, "predict_intent", lambda query: (intent, confidence)
        )

    monkeypatch.setattr(
        router, "generate_agent_reply", lambda intent, query: "mock reply"
    )
    return _set


def test_low_confidence_goes_to_human(mock_intent):
    mock_intent("customer_service", 0.25)
    r = router.route("some vague query")
    assert r["path"] == "human_handoff"
    assert r["destination"] == "customer_human_queue"


def test_human_agent_intent_goes_to_human(mock_intent):
    mock_intent("human_agent", 0.95)
    r = router.route("I want to talk to a person")
    assert r["path"] == "human_handoff"
    assert r["intent"] == "human_agent"


def test_loan_goes_to_credit_evaluation(mock_intent):
    mock_intent("apply_for_loan", 0.90)
    r = router.route("I want a $10,000 loan")
    assert r["path"] == "credit_evaluation"
    assert "loan_amount" in r


def test_confident_query_goes_to_agent_reply(mock_intent):
    mock_intent("activate_card", 0.85)
    r = router.route("Activate my card please")
    assert r["path"] == "agent_reply"
    assert r["intent"] == "activate_card"


# Integration: the router scores loans exactly like the trained MLP


@pytest.fixture
def router_with_mlp(credit_mlp, tmp_path, monkeypatch):
    from credit_mlp import save_credit_model

    model, scaler, threshold = credit_mlp
    save_credit_model(model, scaler, threshold, tmp_path)
    monkeypatch.setattr(router, "CREDIT_MODEL_DIR", tmp_path)
    monkeypatch.setattr(router, "_CREDIT_MODEL", None)
    return credit_mlp


def test_router_scores_credit_test_like_the_model(router_with_mlp, credit_data):
    from credit_mlp import predict_proba
    from sklearn.metrics import roc_auc_score
    from utils import CREDIT_FEATURES, CREDIT_TARGET

    model, scaler, threshold = router_with_mlp
    credit_test = credit_data[2]

    expected = predict_proba(
        model, scaler.transform(credit_test[CREDIT_FEATURES].values)
    )
    results = [router.evaluate_credit(q) for q in credit_test["instruction"]]
    scores = np.array([r["risk_score"] for r in results])

    np.testing.assert_allclose(scores, expected, rtol=1e-5)
    y = credit_test[CREDIT_TARGET].values
    assert roc_auc_score(y, scores) == pytest.approx(roc_auc_score(y, expected))
    assert all(r["approved"] == (r["risk_score"] < threshold) for r in results)


def test_route_recommendation_follows_the_threshold(
    router_with_mlp, credit_data, mock_intent
):
    mock_intent("apply_for_loan", 0.90)
    _, _, threshold = router_with_mlp
    for query in credit_data[2]["instruction"].head(30):
        r = router.route(query)
        approve = "APPROVE." in r["response"]
        assert approve == (r["risk_score"] < threshold), (
            r["risk_score"],
            threshold,
            r["response"],
        )


def test_agent_reply_uses_the_evaluated_generation_function(monkeypatch):
    """The notebook evaluates reply_base_model.generate_reply; the router must use the same one."""
    calls = []
    monkeypatch.setattr(router, "load_qwen", lambda: ("model", "tokenizer"))
    monkeypatch.setattr(
        router, "generate_reply", lambda *args: calls.append(args) or "reply"
    )
    assert router.generate_agent_reply("find_ATM", "where is an ATM?") == "reply"
    assert calls == [("model", "tokenizer", "find_ATM", "where is an ATM?")]


def test_router_imports_the_evaluated_generation_function():
    import reply_base_model

    assert router.generate_reply is reply_base_model.generate_reply
