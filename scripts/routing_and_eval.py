"""
routing_and_eval.py — 3-Path AI Triage Pipeline

Part E. You write `extract_amount` and `route`, the three routing rules.
Given as is: loading and caching the three models (`load_distilbert`, `load_qwen`,
the credit MLP), `predict_intent`, `get_credit_db`, `evaluate_credit` and
`generate_agent_reply`. `route` is what evaluation/run.py calls for every query.
"""

import importlib.util

_orig_find_spec = importlib.util.find_spec


def _mock_find_spec(name, package=None):
    if name == "torchao":
        return None
    return _orig_find_spec(name, package)


importlib.util.find_spec = _mock_find_spec

import re

import numpy as np
import pandas as pd
import torch
from credit_mlp import load_credit_model, predict_proba
from peft import PeftModel
from reply_base_model import generate_reply
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)
from triage_distilbert import predict_intents
from utils import BANKING_CSV, CREDIT_FEATURES, MODELS_DIR, setup_logging

CONFIDENCE_THRESHOLD = 0.40
MAX_LOAN_AMOUNT = 40_000
CREDIT_MODEL_DIR = MODELS_DIR
APPROVED = "Your loan is pre-approved!"
REVIEW = "Please visit your nearest branch for further review."

log = setup_logging("routing")

# Cached models and data
_DISTILBERT_MODEL = None
_DISTILBERT_TOKENIZER = None
_QWEN_MODEL = None
_QWEN_TOKENIZER = None
_CREDIT_MODEL = None  # (model, scaler, threshold) once loaded
_CREDIT_DB = None


# 1. Intent Classification (DistilBERT)
def load_distilbert():
    """Load and cache the fine-tuned DistilBERT model."""
    global _DISTILBERT_MODEL, _DISTILBERT_TOKENIZER
    if _DISTILBERT_MODEL is not None:
        return _DISTILBERT_MODEL, _DISTILBERT_TOKENIZER

    model_dir = MODELS_DIR / "distilbert_triage"
    if not model_dir.exists():
        log.warning(
            f"DistilBERT model not found at {model_dir}. Please run triage_distilbert.py first."
        )
        return None, None

    _DISTILBERT_TOKENIZER = AutoTokenizer.from_pretrained(str(model_dir))
    _DISTILBERT_MODEL = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir)
    )
    _DISTILBERT_MODEL.eval()
    return _DISTILBERT_MODEL, _DISTILBERT_TOKENIZER


def predict_intent(query: str):
    """Predict customer intent and confidence score from raw query text."""
    model, tokenizer = load_distilbert()
    if model is None or tokenizer is None:
        return (
            "customer_service",
            0.40,
        )  # Low confidence fallback if model not yet trained

    intents, confidences = predict_intents(model, tokenizer, [query])
    return intents[0], float(confidences[0])


#  2. Credit Risk Classifier (Path 2: apply_for_loan)
DEFAULT_LOAN_AMOUNT = 10_000.0
AMOUNT_SCALES = {"": 1, "k": 1_000, "thousand": 1_000, "million": 1_000_000}
# One pattern for both forms, so the first amount in the text wins whatever its form:
# "20,000 dollars, paying $600 a month" asks for 20,000.
AMOUNT_PATTERN = re.compile(
    r"""
    (?:\$|\busd)\s*(?P<after_sign>\d[\d,]*(?:\.\d{1,2})?)      # $8,000.00
        (?:\s*(?P<scale_a>k|thousand|million)\b)?              # $15k
    | (?<![\d.,])(?P<before_unit>\d[\d,]*(?:\.\d{1,2})?)       # 50000 dollars
        (?:\s*(?P<scale_b>k|thousand|million))?\s*(?:dollars?\b|usd\b|\$)
    """,
    re.IGNORECASE | re.VERBOSE,
)


def extract_amount(text: str) -> float:
    """
    Extract dollar amount from query text, defaulting to $10,000.

    Args:
    - text: the customer's query.

    Returns:
    float: the first amount the query mentions, without commas; 10000.0 if there is none.

    Steps:
    1. First, look for an amount after a dollar sign: "$8,000.00", "$5000", "$ 1,000,000".
       The number may have thousands commas and two decimals.
    2. Then, if there is none, look for a number followed by "dollar", "dollars", "usd"
       or "$": "50000 dollars", "25,000 USD", "300$".
    3. Finally, remove the commas and return the first match as a float, or 10000.0.

    `evaluate_credit` uses the amount when the query is not one of the loan rows in
    banking.csv, and sends any amount above MAX_LOAN_AMOUNT to manual review. Getting
    the amount wrong can send a loan the model can't judge to an automated decision.
    The evaluation checks the extracted amount of every loan request.

    Example:
    >>> extract_amount("I want a loan of $8,000.00")
    8000.0
    >>> extract_amount("I need 50000 dollars for a car")
    50000.0
    >>> extract_amount("I want a loan please")
    10000.0
    """
    # TODO (Part E): two regexes, tried in order, then the default.
    # 1. re.findall(r"\$\s*(...)", text): digits and commas, optionally a "." and 2 decimals.
    # 2. re.findall(r"(...)\s*(?:dollars?|usd|\$)", text, re.IGNORECASE)
    # 3. float(matches[0].replace(",", "")), or 10000.0 when neither finds anything.
    # Take into account that:
    #   - float("8,000") raises ValueError: strip the commas first.
    #   - Only the first amount counts: "borrow $20,000 over 36 months, paying $600" asks
    #     for $20,000.
    #   - Other numbers in the query (a term in months, a year) are not the amount.
    match = AMOUNT_PATTERN.search(text)
    if match is None:
        return DEFAULT_LOAN_AMOUNT
    number = match["after_sign"] or match["before_unit"]
    suffix = (match["scale_a"] or match["scale_b"] or "").lower()
    return float(number.replace(",", "")) * AMOUNT_SCALES[suffix]


def get_credit_db():
    """Load and cache the customer credit profile database from banking.csv."""
    global _CREDIT_DB
    if _CREDIT_DB is not None:
        return _CREDIT_DB
    try:
        df = pd.read_csv(BANKING_CSV)
        loan_records = df[df["intent"] == "apply_for_loan"].dropna(
            subset=CREDIT_FEATURES
        )
        _CREDIT_DB = loan_records
    except Exception as e:  # noqa: BLE001 — best-effort load; caller handles the fallback
        log.warning(f"Could not load customer database: {e}")
        _CREDIT_DB = pd.DataFrame()
    return _CREDIT_DB


def evaluate_credit(query: str) -> dict:
    """
    Evaluate loan application with the credit risk classifier (Path 2).
    Retrieves the customer's actual 19-feature credit profile from the database if available.
    """
    global _CREDIT_MODEL
    db = get_credit_db()

    profile = None
    amount = None

    # Check if query matches a customer record in the database
    if not db.empty:
        match = db[db["instruction"].str.strip() == query.strip()]
        if not match.empty:
            customer_row = match.iloc[0]
            amount = float(customer_row["cr_loan_amnt"])
            profile = customer_row[CREDIT_FEATURES].values.astype(float).reshape(1, -1)

    # Fallback to regex extraction if not found in database
    if amount is None:
        amount = extract_amount(query)

    # Guardrail: amounts over $40,000 exceed the training dataset cap
    if amount > MAX_LOAN_AMOUNT:
        return {
            "amount": amount,
            "risk_score": 1.0,
            "approved": False,
            "decision": f"{REVIEW} (Requested amount exceeds $40,000 automated limit)",
        }

    # If applicant was not in database, construct baseline with requested amount
    if profile is None:
        profile = np.array(
            [
                [
                    amount,
                    36.0,
                    12.0,
                    amount / 30.0,
                    2.0,
                    10.0,
                    5.0,
                    1.0,
                    60000.0,
                    1.0,
                    2.0,
                    18.0,
                    0.0,
                    1.0,
                    10.0,
                    0.0,
                    5000.0,
                    40.0,
                    15.0,
                ]
            ]
        )

    # Load the trained MLP with the scaler it was trained with and its cost-based threshold
    if _CREDIT_MODEL is None:
        _CREDIT_MODEL = load_credit_model(CREDIT_MODEL_DIR)
        if _CREDIT_MODEL is None:
            log.warning(
                f"Credit MLP not found in {CREDIT_MODEL_DIR}. Run Part B of the notebook first."
            )

    if _CREDIT_MODEL is not None:
        model, scaler, threshold = _CREDIT_MODEL
        risk_score = float(predict_proba(model, scaler.transform(profile))[0])
        approved = risk_score < threshold
        return {
            "amount": amount,
            "risk_score": risk_score,
            "approved": approved,
            "decision": APPROVED if approved else REVIEW,
        }

    # Heuristic fallback if model not yet trained
    if amount <= 25_000:
        return {
            "amount": amount,
            "risk_score": 0.15,
            "approved": True,
            "decision": APPROVED,
        }
    return {"amount": amount, "risk_score": 0.60, "approved": False, "decision": REVIEW}


# 3. Qwen Agent (Path 3)


def load_qwen():
    """Load and cache the fine-tuned Qwen model."""
    global _QWEN_MODEL, _QWEN_TOKENIZER
    if _QWEN_MODEL is not None:
        return _QWEN_MODEL, _QWEN_TOKENIZER

    base_name = "Qwen/Qwen2.5-0.5B-Instruct"
    lora_dir = MODELS_DIR / "qwen_lora"

    try:
        if lora_dir.exists():
            tokenizer = AutoTokenizer.from_pretrained(
                str(lora_dir), trust_remote_code=True
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            base = AutoModelForCausalLM.from_pretrained(
                base_name,
                torch_dtype=torch.float16
                if torch.cuda.is_available()
                else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
                trust_remote_code=True,
            )
            model = PeftModel.from_pretrained(base, str(lora_dir))
        else:
            tokenizer = AutoTokenizer.from_pretrained(base_name, trust_remote_code=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                base_name,
                torch_dtype=torch.float16
                if torch.cuda.is_available()
                else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
                trust_remote_code=True,
            )
        model.eval()
        _QWEN_MODEL = model
        _QWEN_TOKENIZER = tokenizer
        return _QWEN_MODEL, _QWEN_TOKENIZER
    except Exception as e:  # noqa: BLE001 — best-effort load; caller handles the fallback
        log.error(f"Could not load Qwen: {e}")
        return None, None


def generate_agent_reply(intent: str, query: str) -> str:
    """Generate customer reply using Qwen with the same prompt it was fine-tuned on."""
    model, tokenizer = load_qwen()
    if model is None or tokenizer is None:
        return "[Reply unavailable: Qwen model not loaded]"

    return generate_reply(model, tokenizer, intent, query)


# 4. Main 3-Path Routing Function
def route(query: str, threshold: float = CONFIDENCE_THRESHOLD) -> dict:
    """
    Route customer query into exactly one of 3 ticket queues:
      1. Low confidence (< threshold) OR intent == 'human_agent' -> customer_human_queue
      2. apply_for_loan -> financial_queue (with automated recommendation)
      3. Confident query -> automated_it_queue (with Qwen pre-response)

    Args:
    - query: the customer's message, and nothing else. The evaluation calls route() with
      only the query: the true intent is never passed in.
    - threshold: the confidence below which a human takes the ticket.

    Returns:
    dict with "path", "intent", "confidence", "destination" and "response" for every
        path, plus "loan_amount" and "risk_score" for the credit path:

        | path                | destination            | response                                |
        | human_handoff       | customer_human_queue   | "[Ticket added to Customer Service queue |
        |                     |                        |  for manual review. Reason: <reason>]"  |
        | credit_evaluation   | financial_queue        | "Applicant score: <0.00>. Automated     |
        |                     |                        |  recommendation: <APPROVE or REJECT     |
        |                     |                        |  (Manual Review Required)>."            |
        | agent_reply         | automated_it_queue     | "PRE-RESPONSE GENERATED:\\n<reply>\\n     |
        |                     |                        |  [Pre-response sent to DB for           |
        |                     |                        |  placeholder interpolation]"            |

        <reason> is "Intent is 'human_agent'." or "Low confidence (<confidence as %>).".

    Steps:
    1. First, get (intent, confidence) with `predict_intent(query)`.
    2. Then, rule 1: if the confidence is below threshold, or the intent is
       "human_agent", return the human handoff.
    3. Then, rule 2: if the intent is "apply_for_loan", run `evaluate_credit(query)` and
       return the credit evaluation, with its amount, risk score and recommendation
       (APPROVE when credit["approved"] is True).
    4. Finally, otherwise, generate a reply with `generate_agent_reply(intent, query)`
       and return the agent reply.

    The order of the rules matters. A loan request the classifier is unsure about goes
    to a human, not to the credit model: a decision about money should not rest on an
    intent the classifier itself doubts.

    Example:
    >>> r = route("I want to block my card, it was stolen")      # confident block_card
    >>> r["path"], r["destination"], r["response"].startswith("PRE-RESPONSE GENERATED:")
    ('agent_reply', 'automated_it_queue', True)
    >>> route("I want to talk to a person")["destination"]
    'customer_human_queue'
    """
    # TODO (Part E): the three routing rules, in order.
    # 1. intent, confidence = predict_intent(query)
    # 2. if confidence < threshold or intent == "human_agent": return the human_handoff dict.
    # 3. if intent == "apply_for_loan": credit = evaluate_credit(query); return the
    #    credit_evaluation dict with loan_amount=credit["amount"], risk_score=credit["risk_score"].
    # 4. agent_reply = generate_agent_reply(intent, query); return the agent_reply dict.
    # Take into account that:
    #   - Use the threshold argument, not CONFIDENCE_THRESHOLD: the tests pass their own.
    #   - "Below" is strict: a confidence of exactly the threshold is routed automatically.
    #   - Call predict_intent, evaluate_credit and generate_agent_reply through their
    #     names in this module: the tests replace them to avoid loading the models.
    #   - Keep the response wrappers exactly as in the table: the evaluation strips the
    #     agent wrapper to read Qwen's reply.
    intent, confidence = predict_intent(query)

    if confidence < threshold or intent == "human_agent":
        reason = (
            "Intent is 'human_agent'."
            if intent == "human_agent"
            else f"Low confidence ({confidence:.1%})."
        )
        return {
            "path": "human_handoff",
            "intent": intent,
            "confidence": confidence,
            "destination": "customer_human_queue",
            "response": (
                "[Ticket added to Customer Service queue for manual review. "
                f"Reason: {reason}]"
            ),
        }

    if intent == "apply_for_loan":
        credit = evaluate_credit(query)
        recommendation = (
            "APPROVE" if credit["approved"] else "REJECT (Manual Review Required)"
        )
        return {
            "path": "credit_evaluation",
            "intent": intent,
            "confidence": confidence,
            "destination": "financial_queue",
            "loan_amount": credit["amount"],
            "risk_score": credit["risk_score"],
            "response": (
                f"Applicant score: {credit['risk_score']:.2f}. "
                f"Automated recommendation: {recommendation}."
            ),
        }

    agent_reply = generate_agent_reply(intent, query)
    return {
        "path": "agent_reply",
        "intent": intent,
        "confidence": confidence,
        "destination": "automated_it_queue",
        "response": (
            f"PRE-RESPONSE GENERATED:\n{agent_reply}\n"
            "[Pre-response sent to DB for placeholder interpolation]"
        ),
    }


# Backwards compatibility alias
route_query = route
