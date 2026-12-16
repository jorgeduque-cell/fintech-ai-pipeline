"""
test_failure_checks.py — Tests for failure_checks.py

The fixture in tests/fixtures/failure_cases.json has planted failures and clean
replies, including ambiguous ones that must not be flagged.

These are public examples. Grading runs these same tests on a larger fixture with
different replies, so a detector has to follow the rule, not these cases.

Usage:
    pytest tests/test_failure_checks.py
"""

import json
from pathlib import Path

import pytest
from failure_checks import (
    IntentCentroids,
    failure_summary,
    invented_contacts,
    invented_placeholders,
    repetitions,
    run_checks,
    script_change,
    worst_examples,
)

CASES = json.loads(
    (Path(__file__).parent / "fixtures" / "failure_cases.json").read_text()
)
FAILURES = [
    "bracket_placeholders",
    "invented_contacts",
    "script_change",
    "repetitions",
    "wrong_intent",
]


@pytest.fixture(scope="module")
def centroids(splits):
    train, _, _ = splits
    return IntentCentroids().fit(train["response"], train["intent"])


@pytest.fixture(scope="module")
def fixture_results(centroids):
    return [
        run_checks([case["reply"]], [case["intent"]], centroids)[0] for case in CASES
    ]


# Fixture: detection rate and no false positives


@pytest.mark.parametrize("failure", FAILURES)
def test_detects_planted_failures(failure, fixture_results):
    planted = [
        (c, r) for c, r in zip(CASES, fixture_results) if failure in c["expected"]
    ]
    missed = [c["id"] for c, r in planted if not r[failure]]
    assert len(missed) <= len(planted) // 4, f"{failure} missed {missed}"


@pytest.mark.parametrize("failure", FAILURES)
def test_no_false_positives_on_clean_replies(failure, fixture_results):
    wrong = [
        c["id"]
        for c, r in zip(CASES, fixture_results)
        if r[failure] and not c["expected"]
    ]
    assert not wrong, f"{failure} flagged clean replies {wrong}"


# Detectors on the dataset's own references


def test_centroids_classify_val_references(centroids, splits):
    _, val, _ = splits
    acc = (centroids.predict(val["response"]) == val["intent"].values).mean()
    assert acc > 0.95, f"accuracy={acc:.3f}"


@pytest.mark.parametrize("check", [script_change, repetitions, invented_contacts])
def test_references_almost_never_flagged(check, splits):
    _, val, _ = splits
    flagged = sum(1 for r in val["response"] if check(r))
    assert flagged <= 2, f"{check.__name__} flagged {flagged} references"


# Single detectors


def test_placeholders_and_amounts_are_not_contacts():
    assert (
        invented_contacts(
            "Call {{Customer Support Phone Number}} or visit {{Company Website URL}}."
        )
        == []
    )
    assert (
        invented_contacts(
            "You can transfer up to $10,000.00 per day, 1,250 times a year."
        )
        == []
    )


def test_invented_placeholders_are_names_outside_the_vocabulary():
    vocabulary = {"Customer Support Phone Number"}
    assert (
        invented_placeholders("Call {{Customer Support Phone Number}}.", vocabulary)
        == []
    )
    assert invented_placeholders(
        "Card ending in {{Card Last Digits}}.", vocabulary
    ) == ["Card Last Digits"]
    assert run_checks(
        ["{{Card Last Digits}}"], ["activate_card"], vocabulary=vocabulary
    )[0]["invented_placeholders"]


def test_reply_with_no_shared_words_is_wrong_intent(centroids):
    assert centroids.wrong_intent("Zzzz qqqq.", "activate_card") == [
        {"predicted": None, "margin": 0.0}
    ]


def test_accents_and_emoji_are_latin():
    assert script_change("Café, señor, naïve résumé 😊") == []


@pytest.mark.parametrize("value", ["", None, 123])
def test_edge_cases_pass_every_check(value):
    r = run_checks([value], ["activate_card"])[0]
    assert not any(r.values()), r


# Reporting


def test_summary_and_worst_examples(centroids):
    replies = [
        "Fill in [Your Name].",
        "Fill in [Your Name] and [Your Address].",
        "All good.",
    ]
    intents = ["create_account"] * 3
    results = run_checks(replies, intents, centroids)
    assert failure_summary(results)["bracket_placeholders"] == 2
    worst = worst_examples(results, replies, intents, k=1)["bracket_placeholders"]
    assert [w["index"] for w in worst] == [1]


def test_wrong_intent_ranks_clearest_miss_first(centroids):
    replies = [c["reply"] for c in CASES if c["expected"] == ["wrong_intent"]]
    intents = [c["intent"] for c in CASES if c["expected"] == ["wrong_intent"]]
    results = run_checks(replies, intents, centroids)
    margins = [
        w["evidence"][0]["margin"]
        for w in worst_examples(results, replies, intents)["wrong_intent"]
    ]
    assert margins == sorted(margins, reverse=True)
