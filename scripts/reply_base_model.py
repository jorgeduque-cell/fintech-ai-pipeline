"""
reply_base_model.py — Base Qwen Model & Reply Evaluation

Loads the base Qwen2.5-0.5B-Instruct model, generates replies,
computes quality metrics, and runs the template retrieval baseline.

Part D. You write the metrics `placeholder_fidelity`, `placeholder_metrics`,
`intent_similarity` and `reply_intent_accuracy`, and the `template_retrieval` baseline.
Given as is: the placeholder parsing (`extract_placeholders`, `bracket_placeholders`,
`invented_placeholders`, `placeholder_vocabulary`), the prompt, loading the base Qwen,
`generate_reply` (the router calls this same function), `generate_replies`,
`evaluate_model_replies` and `print_comparison`. `evaluate_model_replies` calls your
metrics, so it stops with the name of the first one still missing.
"""

import re

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine_similarity
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import setup_logging

# Constants
RANDOM_SEED = 42
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 512

# {{Name}} is the only placeholder format the backend knows how to fill.
# [Name] is how models invent their own; it never counts as valid.
PLACEHOLDER_PATTERN = re.compile(r"\{\{([^{}]+)\}\}")
BRACKET_PATTERN = re.compile(
    r"\[([A-Za-z][^\[\]\n]{0,80})\](?!\()"
)  # not markdown links

log = setup_logging("reply_base")


#  Reply quality metrics
def extract_placeholders(text):
    """
    Return ({{...}} names, [...] names) found in a reply, as two sets.

    Example: "Call {{Phone}} or see [Your Website]" returns ({"Phone"}, {"Your Website"}).
    """
    if not text or not isinstance(text, str):
        return set(), set()
    braces = {m.strip() for m in PLACEHOLDER_PATTERN.findall(text)}
    brackets = {m.strip() for m in BRACKET_PATTERN.findall(text)}
    return braces, brackets


def bracket_placeholders(text):
    """[...] placeholders: the backend only fills {{...}}, so these reach the customer as is."""
    return sorted(f"[{b}]" for b in extract_placeholders(text)[1])


def invented_placeholders(text, vocabulary):
    """{{...}} names outside the vocabulary of the training replies: the backend can't fill them."""
    return sorted(extract_placeholders(text)[0] - vocabulary)


def placeholder_vocabulary(responses):
    """Every {{...}} name used in the training responses: the ones the backend can fill."""
    vocab = set()
    for text in responses:
        vocab |= extract_placeholders(text)[0]
    return vocab


def placeholder_fidelity(generated, reference, vocabulary):
    """
    Compare the placeholders of one reply against its reference.

    Returns a dict of sets:
        matched:  in the reply and in the reference
        missing:  in the reference but not in the reply
        extra:    valid (in the vocabulary) but not in the reference
        invented: any [...] placeholder, or a {{...}} name that is neither in the
                  vocabulary nor in the reference; the backend can't fill them

    Args:
    - generated: the reply to score.
    - reference: the dataset's reply for the same query.
    - vocabulary: every {{...}} name in the training replies (`placeholder_vocabulary`).

    Steps:
    1. First, get the {{...}} names of the reply and of the reference with
       `extract_placeholders` (the first set it returns).
    2. Then, find the unknown names: `invented_placeholders(generated, vocabulary)`, minus
       any name the reference itself uses.
    3. Finally, build the four sets. matched and missing are plain set operations
       between reply and reference. extra is what the reply has beyond the reference,
       without the unknown names. invented is the unknown names plus every
       `bracket_placeholders(generated)` (those keep their brackets, e.g. "[Your Name]").

    Every reply name lands in exactly one of matched, extra or invented, so nothing is
    counted twice. The reference wins over the vocabulary: val and test replies use some
    names train never does, and copying the reference's name is never an invention.

    Example:
    >>> vocab = {"Customer Support Phone Number", "Company Website URL", "Credit Card"}
    >>> ref = "Call {{Customer Support Phone Number}} or visit {{Company Website URL}}."
    >>> r = placeholder_fidelity("Call {{Customer Support Phone Number}} or [Your Site]", ref, vocab)
    >>> r["matched"], r["missing"], r["extra"], r["invented"]
    ({'Customer Support Phone Number'}, {'Company Website URL'}, set(), {'[Your Site]'})
    """
    # TODO (Part D): sort the reply's placeholders against the reference's.
    # 1. gen_braces, _ = extract_placeholders(generated); ref_braces, _ = the same on reference
    # 2. unknown = set(invented_placeholders(generated, vocabulary)) - ref_braces
    # 3. matched = gen & ref; missing = ref - gen; extra = gen - ref - unknown;
    #    invented = unknown | set(bracket_placeholders(generated))
    # Take into account that:
    #   - Reuse the given helpers instead of new regexes: the failure detectors use the
    #     same ones, so a placeholder counts the same in the metrics and in the detectors.
    #   - Return sets, not lists: the tests compare with ==.
    gen_braces, _ = extract_placeholders(generated)
    ref_braces, _ = extract_placeholders(reference)
    unknown = set(invented_placeholders(generated, vocabulary)) - ref_braces
    return {
        "matched": gen_braces & ref_braces,
        "missing": ref_braces - gen_braces,
        "extra": gen_braces - ref_braces - unknown,
        "invented": unknown | set(bracket_placeholders(generated)),
    }


def placeholder_metrics(generated, references, vocabulary):
    """
    Aggregate placeholder fidelity over a set of replies.

    Returns:
        placeholder_recall: share of the reference placeholders the replies reproduce
        replies_with_missing / _extra / _invented: replies with at least one of each

    Args:
    - generated: the replies of one system.
    - references: the reference reply of each, in the same order.
    - vocabulary: as in `placeholder_fidelity`.

    Steps:
    1. First, run `placeholder_fidelity` on each (reply, reference) pair.
    2. Then, the recall: total matched names over total reference names (matched +
       missing), adding over all replies. If the references have no placeholders at all,
       the recall is 1.0: there was nothing to reproduce.
    3. Finally, count the replies with a non-empty missing, extra and invented set.

    The recall is pooled (all names over all replies), not a mean of per-reply recalls,
    so a reference with five placeholders weighs more than one with a single one. It
    is what catches a reply that leaves out every placeholder: that reply has nothing
    extra or invented, but its recall is 0.

    Example:
    One faithful reply (2 of 2 names) and one with no placeholders (0 of 2):

    >>> m = placeholder_metrics(["Call {{A}} or {{B}}", "Call us."], ["{{A}} {{B}}"] * 2, {"A", "B"})
    >>> m["placeholder_recall"], m["replies_with_missing"], m["replies_with_invented"]
    (0.5, 1, 0)
    """
    # TODO (Part D): add up placeholder_fidelity over every reply.
    # 1. results = [placeholder_fidelity(g, r, vocabulary) for g, r in zip(generated, references)]
    # 2. n_matched = sum of len(r["matched"]); n_reference = n_matched + sum of len(r["missing"])
    #    placeholder_recall = float(n_matched / n_reference) if n_reference else 1.0
    # 3. replies_with_missing = sum(1 for r in results if r["missing"]), same for extra, invented
    # Take into account that:
    #   - Return exactly the four keys of the docstring: evaluate_model_replies and
    #     print_comparison read them by name.
    results = [
        placeholder_fidelity(g, r, vocabulary) for g, r in zip(generated, references)
    ]
    n_matched = sum(len(r["matched"]) for r in results)
    n_reference = n_matched + sum(len(r["missing"]) for r in results)
    return {
        "placeholder_recall": float(n_matched / n_reference) if n_reference else 1.0,
        "replies_with_missing": sum(1 for r in results if r["missing"]),
        "replies_with_extra": sum(1 for r in results if r["extra"]),
        "replies_with_invented": sum(1 for r in results if r["invented"]),
    }


def intent_similarity(generated, intents, reference_df):
    """
    TF-IDF cosine similarity of each reply to the closest reference of its intent.
    A good reply can be worded like any of the intent's references, not only
    like the one paired with its query.

    reference_df has "response" and "intent" columns (e.g. the test split).

    Args:
    - generated: the replies to score.
    - intents: the intent each reply was asked to answer, in the same order.
    - reference_df: the references to compare against.

    Returns:
    np.ndarray: one similarity in [0, 1] per reply; 0.0 when reference_df has no
        reply of that intent.

    Steps:
    1. First, fit a TfidfVectorizer(max_features=10000, stop_words="english") on the
       reference responses, and transform the generated replies with it.
    2. Then, for each reply, select the reference rows of its own intent and take the
       highest cosine similarity between the reply and them.
    3. Finally, return the similarities as a numpy array.

    The vectorizer is fit on the references only, so the vocabulary is the dataset's,
    and a reply can't raise its score by inventing words. Taking the max over the
    intent's references, not the one paired with the query, is what lets a good reply
    worded like *any* reference score high.

    Example:
    >>> refs = pd.DataFrame({"intent": ["find_ATM", "find_ATM", "block_card"],
    ...                      "response": ["Use the ATM locator in the app.",
    ...                                   "Our website lists every cash machine.",
    ...                                   "Block your card from the Cards tab."]})
    >>> intent_similarity(["Our website lists every cash machine."], ["find_ATM"], refs)
    array([1.])
    >>> intent_similarity(["anything"], ["cancel_loan"], refs)
    array([0.])
    """
    # TODO (Part D): TF-IDF cosine to the closest reference of the same intent.
    # 1. vectorizer.fit_transform(reference_df["response"].astype(str)) for the references,
    #    vectorizer.transform([str(g) for g in generated]) for the replies.
    # 2. ref_intents = reference_df["intent"].to_numpy(); same_intent = refs[ref_intents == intent]
    #    sk_cosine_similarity(gen[i], same_intent).max(), or 0.0 if same_intent has no rows.
    # 3. return np.array(sims)
    # Take into account that:
    #   - Don't fit the vectorizer on the generated replies.
    #   - .max() of an empty similarity matrix raises; check same_intent.shape[0] first.
    #   - generated can hold None or numbers when a model fails; str() them.
    vectorizer = TfidfVectorizer(max_features=10000, stop_words="english")
    refs = vectorizer.fit_transform(reference_df["response"].astype(str))
    gen = vectorizer.transform([str(g) for g in generated])
    ref_intents = reference_df["intent"].to_numpy()

    sims = []
    for i, intent in enumerate(intents):
        same_intent = refs[ref_intents == intent]
        if same_intent.shape[0] == 0:
            sims.append(0.0)
        else:
            sims.append(float(sk_cosine_similarity(gen[i], same_intent).max()))
    return np.array(sims)


# Chat prompt formatting
def format_chat_prompt(intent: str, instruction: str) -> str:
    """Format input as a ChatML user message."""
    return (
        f"You are a helpful customer support agent for a fintech company.\n"
        f"The customer's intent is: {intent}\n\n"
        f"Customer message: {instruction}\n\n"
        f"Write a helpful, professional reply to the customer."
    )


# Base model loading
def load_base_model():
    """
    Load the base Qwen model and tokenizer (no LoRA).

    Returns:
        tuple of (model, tokenizer)
    """
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    return model, tokenizer


# Reply generation
def generate_reply(
    model, tokenizer, intent, instruction, max_new_tokens=MAX_NEW_TOKENS
):
    """
    Generate one reply with greedy decoding and the fine-tuning prompt.
    The router uses this same function, so evaluation measures what production does.
    """
    messages = [{"role": "user", "content": format_chat_prompt(intent, instruction)}]
    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    device = next(model.parameters()).device
    inputs = tokenizer(input_text, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = outputs[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def generate_replies(model, tokenizer, sample_df):
    """
    Generate a reply for every row of sample_df.

    Returns:
        tuple of (generated_replies: list[str], reference_replies: list[str])
    """
    model.eval()
    generated = [
        generate_reply(model, tokenizer, row["intent"], row["instruction"])
        for _, row in sample_df.iterrows()
    ]
    return generated, [str(r) for r in sample_df["response"]]


def reply_intent_accuracy(generated, intents, centroids):
    """
    Share of replies whose nearest TF-IDF intent centroid is the intent they
    were asked to answer. centroids is a fitted failure_checks.IntentCentroids;
    a reply with no words in common with any centroid counts as a miss.

    Args:
    - generated: the replies to score.
    - intents: the intent each reply was asked to answer.
    - centroids: an `IntentCentroids` fit on the training replies (Part D, failure_checks.py).

    Returns:
    float: the share of replies `centroids.wrong_intent` does not flag; 0.0 for no replies.

    Steps:
    1. First, for each (reply, intent) pair, it is a hit when
       `centroids.wrong_intent(reply, intent)` returns an empty list.
    2. Finally, return the mean of the hits as a float.

    This is the reply side of the evaluation's "agent replies that answer the intent Qwen
    was given" criterion, computed the same way, so you can check it before you submit.

    Example:
    >>> c = IntentCentroids().fit(["Activate your card in the app.", "Block your card right away."],
    ...                           ["activate_card", "block_card"])
    >>> reply_intent_accuracy(["Open the app to activate the card.", "Block it now.", "Zzzz."],
    ...                       ["activate_card", "activate_card", "block_card"], c)
    0.3333333333333333
    """
    # TODO (Part D): share of replies whose nearest centroid is their own intent.
    # 1. hits = [not centroids.wrong_intent(g, i) for g, i in zip(generated, intents)]
    # 2. return float(np.mean(hits)) if hits else 0.0
    # Take into account that:
    #   - Use wrong_intent, not predict: it already treats a reply with no known words
    #     as a miss, which predict would silently assign to the first intent.
    hits = [not centroids.wrong_intent(g, i) for g, i in zip(generated, intents)]
    return float(np.mean(hits)) if hits else 0.0


def evaluate_model_replies(generated, sample_df, vocabulary, reference_df, centroids):
    """
    Evaluate generated replies for the rows of sample_df.

    Similarity is against the closest reference of the same intent in
    reference_df; placeholders are compared with each row's own reference;
    reply intent uses the intent centroids (see reply_intent_accuracy).

    Returns:
        dict with mean_similarity, median_similarity, reply_intent_accuracy,
        the placeholder_metrics and total_samples
    """
    similarities = intent_similarity(generated, sample_df["intent"], reference_df)
    references = [str(r) for r in sample_df["response"]]
    return {
        "mean_similarity": float(np.mean(similarities)),
        "median_similarity": float(np.median(similarities)),
        "reply_intent_accuracy": reply_intent_accuracy(
            generated, sample_df["intent"], centroids
        ),
        **placeholder_metrics(generated, references, vocabulary),
        "total_samples": len(generated),
    }


# Template retrieval baseline
def template_retrieval(train_df, sample_df):
    """
    Baseline: answer with the first training reply of the same intent.

    Args:
    - train_df: the training split, with "intent" and "response" columns.
    - sample_df: the rows to answer (Part D's stratified sample).

    Returns:
        tuple of (retrieved_replies: list[str], reference_replies: list[str]).
        An intent that train_df doesn't have gets "".

    Steps:
    1. First, take the first training response of each intent (group by intent).
    2. Then, look up the intent of each row of sample_df.
    3. Finally, return those replies and sample_df's own responses, both as strings.

    The baseline knows the intent and nothing else about the query. It is the bar a
    generative model has to beat to be worth running: read a few of its replies next
    to their queries before you trust what the metrics say about it.

    Example:
    >>> train = pd.DataFrame({"intent": ["a", "a", "b"], "response": ["a1", "a2", "b1"]})
    >>> sample = pd.DataFrame({"intent": ["b", "a"], "response": ["ref b", "ref a"]})
    >>> template_retrieval(train, sample)
    (['b1', 'a1'], ['ref b', 'ref a'])
    """
    # TODO (Part D): the first training reply of the same intent.
    # 1. first_reply = train_df.groupby("intent")["response"].first()
    # 2. retrieved = [str(first_reply.get(intent, "")) for intent in sample_df["intent"]]
    # 3. return retrieved, [str(r) for r in sample_df["response"]]
    # Take into account that:
    #   - "First" means in train_df's row order, not a random one: the baseline must
    #     give the same replies every run.
    first_reply = train_df.groupby("intent")["response"].first()
    retrieved = [str(first_reply.get(intent, "")) for intent in sample_df["intent"]]
    return retrieved, [str(r) for r in sample_df["response"]]


# Comparison table
def print_comparison(template_metrics, base_metrics, finetuned_metrics=None):
    """Print a side-by-side comparison table of all evaluation results."""
    columns = [("Template", template_metrics), ("Base Qwen", base_metrics)]
    if finetuned_metrics:
        columns.append(("LoRA Qwen", finetuned_metrics))

    def fmt(metrics, key):
        if key not in metrics:
            return "n/a"
        if key == "reply_intent_accuracy":
            return f"{metrics[key]:.1%}"
        if key in ("mean_similarity", "median_similarity", "placeholder_recall"):
            return f"{metrics[key]:.3f}"
        return f"{metrics[key]}/{metrics['total_samples']}"

    rows = [
        ("Mean Similarity", "mean_similarity"),
        ("Median Similarity", "median_similarity"),
        ("Reply Intent Accuracy", "reply_intent_accuracy"),
        ("Placeholder Recall", "placeholder_recall"),
        ("Replies w/ Missing Placeholders", "replies_with_missing"),
        ("Replies w/ Extra Placeholders", "replies_with_extra"),
        ("Replies w/ Invented Placeholders", "replies_with_invented"),
    ]
    width = 34 + 11 * len(columns)
    print(f"\n{'=' * width}")
    print("  REPLY GENERATION — COMPARISON TABLE")
    print(f"{'=' * width}")
    print(f"  {'Metric':<32}" + "".join(f" {name:>10}" for name, _ in columns))
    print(f"  {'-' * 32}" + "".join(f" {'-' * 10}" for _ in columns))
    for label, key in rows:
        print(f"  {label:<32}" + "".join(f" {fmt(m, key):>10}" for _, m in columns))
    print(f"{'=' * width}\n")
