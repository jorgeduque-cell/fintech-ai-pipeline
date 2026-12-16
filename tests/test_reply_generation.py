"""
test_reply_generation.py — Tests for reply_base_model.py

Usage:
    pytest tests/test_reply_generation.py
"""

import pandas as pd
import pytest
from reply_base_model import (
    extract_placeholders,
    intent_similarity,
    placeholder_fidelity,
    placeholder_metrics,
    placeholder_vocabulary,
    reply_intent_accuracy,
    template_retrieval,
)

VOCAB = {"Customer Support Phone Number", "Company Website URL", "Credit Card", "Name"}
REF = "Call {{Customer Support Phone Number}} or visit {{Company Website URL}}."


# Tests for extract_placeholders


def test_extracts_braces_and_brackets():
    braces, brackets = extract_placeholders(
        "Hi {{Name}}, call [Your Support Phone] or {{ Credit Card }}"
    )
    assert braces == {"Name", "Credit Card"}
    assert brackets == {"Your Support Phone"}


@pytest.mark.parametrize("value", ["", None, 123])
def test_edge_cases_return_empty(value):
    assert extract_placeholders(value) == (set(), set())


def test_single_braces_and_markdown_links_are_not_placeholders():
    braces, brackets = extract_placeholders(
        "Use {single} braces and see [our site](https://x.com), step [1]"
    )
    assert braces == set() and brackets == set()


def test_vocabulary_only_keeps_brace_names():
    vocab = placeholder_vocabulary(
        ["Call {{Phone}}", "See [your location] and {{Website}}", None]
    )
    assert vocab == {"Phone", "Website"}


# Tests for placeholder_fidelity


def test_faithful_reply_has_no_errors():
    r = placeholder_fidelity(
        "Phone: {{Customer Support Phone Number}}, web: {{Company Website URL}}",
        REF,
        VOCAB,
    )
    assert r["matched"] == {"Customer Support Phone Number", "Company Website URL"}
    assert r["missing"] == r["extra"] == r["invented"] == set()


def test_reply_without_placeholders_misses_them_all():
    """The base model's failure: it writes no placeholders at all."""
    r = placeholder_fidelity(
        "Please call our support line or visit our website.", REF, VOCAB
    )
    assert r["missing"] == {"Customer Support Phone Number", "Company Website URL"}
    assert r["matched"] == r["extra"] == r["invented"] == set()


def test_valid_placeholder_not_in_reference_is_extra():
    r = placeholder_fidelity(
        "Call {{Customer Support Phone Number}}, visit {{Company Website URL}}, use {{Credit Card}}",
        REF,
        VOCAB,
    )
    assert r["extra"] == {"Credit Card"}
    assert r["invented"] == set()


def test_unknown_brace_placeholder_is_invented():
    r = placeholder_fidelity(
        "Call {{Customer Support Phone Number}} or {{Card Nmber}}", REF, VOCAB
    )
    assert r["invented"] == {"Card Nmber"}
    assert r["missing"] == {"Company Website URL"}
    assert r["extra"] == set()


def test_bracket_placeholder_is_invented():
    r = placeholder_fidelity(
        "Call [Your Support Phone Number] or {{Company Website URL}}", REF, VOCAB
    )
    assert r["invented"] == {"[Your Support Phone Number]"}
    assert r["missing"] == {"Customer Support Phone Number"}


def test_name_from_the_reference_is_never_invented():
    """Val references use names that train doesn't; copying them is correct."""
    r = placeholder_fidelity(
        "Your {{Savings Account}} is ready", "Your {{Savings Account}} is ready", VOCAB
    )
    assert r["matched"] == {"Savings Account"}
    assert r["invented"] == set()


def test_reference_without_placeholders():
    r = placeholder_fidelity(
        "Your card is on its way, {{Name}}.", "Your card is on its way.", VOCAB
    )
    assert r["extra"] == {"Name"}
    assert r["missing"] == set()


# Tests for placeholder_metrics


def test_metrics_aggregate_over_replies():
    generated = [
        "Phone: {{Customer Support Phone Number}}, web: {{Company Website URL}}",  # faithful
        "Please call us.",  # 2 missing
        "Call {{Customer Support Phone Number}} or [Your Website]",  # 1 missing, 1 invented
        "Call {{Customer Support Phone Number}}, {{Company Website URL}}, {{Name}}",  # 1 extra
    ]
    m = placeholder_metrics(generated, [REF] * 4, VOCAB)
    assert m["placeholder_recall"] == pytest.approx(5 / 8)
    assert m["replies_with_missing"] == 2
    assert m["replies_with_extra"] == 1
    assert m["replies_with_invented"] == 1


def test_omitting_placeholders_scores_worse_than_using_them():
    """The old metric rewarded the reply that leaves out every placeholder."""
    faithful = placeholder_metrics(
        ["Phone: {{Customer Support Phone Number}}, web: {{Company Website URL}}"],
        [REF],
        VOCAB,
    )
    omitted = placeholder_metrics(["Please call our support line."], [REF], VOCAB)
    assert faithful["placeholder_recall"] > omitted["placeholder_recall"]
    assert faithful["replies_with_missing"] < omitted["replies_with_missing"]


def test_recall_is_1_when_references_have_no_placeholders():
    assert placeholder_metrics(["Hi"], ["Hello"], VOCAB)["placeholder_recall"] == 1.0


# Tests for template_retrieval


def test_template_retrieval_returns_first_train_reply_of_the_intent():
    train = pd.DataFrame({"intent": ["a", "a", "b"], "response": ["a1", "a2", "b1"]})
    val = pd.DataFrame({"intent": ["b", "a"], "response": ["ref b", "ref a"]})
    retrieved, refs = template_retrieval(train, val)
    assert retrieved == ["b1", "a1"]
    assert refs == ["ref b", "ref a"]


# Tests for intent_similarity

REFS = pd.DataFrame(
    {
        "intent": ["find_ATM", "find_ATM", "block_card"],
        "response": [
            "Use the ATM locator in the app to find the nearest machine.",
            "Our website lists every cash machine near your location.",
            "Block your card right away from the Cards tab.",
        ],
    }
)


def test_similarity_uses_the_closest_reference_of_the_intent():
    sims = intent_similarity(
        ["Our website lists every cash machine near your location."], ["find_ATM"], REFS
    )
    assert sims[0] == pytest.approx(1.0, abs=1e-6)


def test_similarity_ignores_references_of_other_intents():
    text = "Block your card right away from the Cards tab."
    own = intent_similarity([text], ["block_card"], REFS)[0]
    other = intent_similarity([text], ["find_ATM"], REFS)[0]
    assert own == pytest.approx(1.0, abs=1e-6)
    assert other < 0.5


def test_similarity_is_0_for_unknown_intent():
    assert intent_similarity(["anything"], ["cancel_loan"], REFS)[0] == 0.0


def test_reply_intent_accuracy_counts_replies_closest_to_their_intent():
    from failure_checks import IntentCentroids

    centroids = IntentCentroids().fit(
        ["Activate your card in the app.", "Block your card right away."],
        ["activate_card", "block_card"],
    )
    replies = ["Open the app to activate the card.", "Block it now.", "Zzzz."]
    assert (
        reply_intent_accuracy(
            replies, ["activate_card", "activate_card", "block_card"], centroids
        )
        == 1 / 3
    )
