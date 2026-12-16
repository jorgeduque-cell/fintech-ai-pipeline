"""
failure_checks.py — Simple detectors for reply failures

One function per failure type. Each returns the evidence it found in a reply
(an empty list means the reply passes), so the notebook can count failures and
show the worst examples:

    bracket_placeholders    [Your Name]-style placeholders the backend can't fill
    invented_placeholders   {{...}} names that never appear in the training replies
    invented_contacts       concrete phone numbers, URLs, emails or card-like numbers
    script_change           letters from a non-Latin alphabet (e.g. Chinese) mid-reply
    repetitions             the same phrase over and over
    IntentCentroids         the reply answers a different intent than the query's

Part D. You write `invented_contacts`, `script_change`, `repetitions`, and
`IntentCentroids.fit` and `IntentCentroids.similarities`.
Given as is: the two placeholder checks (in reply_base_model.py),
`IntentCentroids.predict` and `.wrong_intent`, and the reporting: `CHECKS`,
`run_checks`, `failure_summary`, `worst_examples` and `save_failure_examples`.

Each detector is graded on replies you haven't seen: planted failures it must catch,
and clean replies (some of them tricky) it must not flag. The public examples in
tests/fixtures/failure_cases.json show the kind of reply to expect. A detector that
only matches those examples will miss the others: write the rule, not the examples.
"""

import json
import re
import unicodedata
from collections import Counter

import numpy as np

# The placeholder checks live with the placeholder metrics, so both count the same way
from reply_base_model import bracket_placeholders, invented_placeholders
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from utils import REPORTS_DIR, setup_logging

log = setup_logging("failure_checks")


#  1. Invented placeholders: bracket_placeholders and invented_placeholders (reply_base_model.py)


#  2. Invented contact data
CONTACT_PATTERN = re.compile(
    r"""
    [\w.+-]+@[\w-]+(?:\.[\w-]+)+                              # email
    | (?:https?://|www\.)[^\s<>"')\]]*[^\s<>"')\].,;:!?]      # URL, no final punctuation
    | \b[\w-]+(?:\.[\w-]+)*\.(?:com|org|net)\b(?:/[\w./-]*\w)?  # bare domain
    | (?<![\w$€£.,])\+?\(?\d[\d ()-]{6,}\d(?![.,]?\d)         # phone or card number
    | (?<![\w$€£.,])(?:\+?\d{1,3}\.)?\d{3}\.\d{3}\.\d{4}(?!\d)  # phone with dots
    """,
    re.IGNORECASE | re.VERBOSE,
)
MIN_CONTACT_DIGITS = 10
# Two dates in a row ("2024-01-15 - 2024-02-20") have as many digits as a phone
DATE_PATTERN = re.compile(
    r"\b(?:(?:19|20)\d{2}-\d{1,2}-\d{1,2}|\d{1,2}-\d{1,2}-(?:19|20)\d{2})\b"
)


def _is_short_number(match):
    """True for a number match that, without its dates, is too short to be a contact."""
    if not re.fullmatch(r"[\d +().-]+", match):
        return False
    digits = re.sub(r"\D", "", DATE_PATTERN.sub("", match))
    return len(digits) < MIN_CONTACT_DIGITS


def invented_contacts(text):
    """
    Concrete phone numbers, emails, URLs or card numbers: they should be {{placeholders}}.

    Args:
    - text: one reply. Anything that isn't a string (None, a number) counts as "".

    Returns:
    list[str]: every concrete contact found, as it appears in the text; [] if none.

    Steps:
    1. First, write one regex (re.IGNORECASE) with an alternative for each kind of
       contact: an email (something@something.tld), a URL (http://, https:// or www.),
       a bare domain (word.com, .org, .net) and a phone or card number (a digit, then
       digits, spaces, parentheses or dashes, then a digit, long enough to be a phone).
    2. Then, drop the matches that contain a placeholder: "https://{{Company Website URL}}"
       is the backend's job to fill and is not invented.
    3. Finally, drop the number matches with fewer than 10 digits, and return the rest.

    The training replies never contain a real phone, email or URL: they use
    {{Customer Support Phone Number}} and {{Company Website URL}}. A concrete one in a
    reply was made up by the model, and would reach a customer as if it were real.
    The hard part is what must *not* match: money amounts, dates, times, percentages and
    short reference numbers are ordinary in a bank reply.

    Example:
    >>> invented_contacts("Call us at +1 (800) 555-0199 or write to help@bank.com.")
    ['+1 (800) 555-0199', 'help@bank.com']
    >>> invented_contacts("Call {{Customer Support Phone Number}} or visit {{Company Website URL}}.")
    []
    >>> invented_contacts("You can transfer up to $10,000.00 per day.")
    []
    """
    # TODO (Part D): find concrete contacts with one regex, then filter.
    # 1. pattern = re.compile(r"<email>|<url>|<domain>|<phone or card>", re.IGNORECASE)
    #    and found = pattern.findall(_text(text))
    # 2. Keep only the matches without "{{" in them.
    # 3. Drop a match that starts with a digit (or "+digit") and has fewer than 10 digits.
    # Take into account that:
    #   - Use _text(text), so None and numbers are treated as an empty reply.
    #   - Look at how amounts are written in banking.csv ($10,000.00, 1,250): a commas
    #     and dots run must not read as a phone number.
    #   - Run your function over the val references (the test does): it should flag
    #     almost none of them.
    found = (m.group() for m in CONTACT_PATTERN.finditer(_text(text)))
    return [m for m in found if "{{" not in m and not _is_short_number(m)]


#  3. Change of alphabet
def script_change(text):
    """
    Letters that aren't Latin (accents are fine): Qwen sometimes switches to Chinese.

    Args:
    - text: one reply.

    Returns:
    list[str]: the distinct non-Latin letters found, sorted; [] if none.

    Steps:
    1. First, keep the characters that are letters: unicodedata.category(ch) starts with "L".
    2. Finally, keep those whose unicodedata.name(ch, "") doesn't start with "LATIN",
       and return them as a sorted list without repeats.

    Checking letters by their Unicode name is what lets "é", "ñ" and "ï" pass (their names
    are "LATIN SMALL LETTER E WITH ACUTE"...) while "您" or "Ж" fail. Emoji, digits and
    punctuation are not letters at all, so they never reach the name check.

    Example:
    >>> script_change("Your card is active. 您的卡已激活。")
    ['卡', '已', '您', '活', '激', '的']
    >>> script_change("Café, señor, naïve résumé 😊")
    []
    """
    # TODO (Part D): letters whose Unicode name isn't LATIN.
    # 1. letters = [ch for ch in _text(text) if unicodedata.category(ch).startswith("L")]
    # 2. return sorted({ch for ch in letters if not unicodedata.name(ch, "").startswith("LATIN")})
    # Take into account that:
    #   - A check like ch.isascii() would flag every accented letter.
    letters = [ch for ch in _text(text) if unicodedata.category(ch).startswith("L")]
    return sorted(
        {ch for ch in letters if not unicodedata.name(ch, "").startswith("LATIN")}
    )


#  4. Repetitions
def repetitions(text, n=8, min_repeats=3):
    """
    The same n words in a row, 3+ times.

    Args:
    - text: one reply.
    - n: how many consecutive words make one phrase.
    - min_repeats: how many times the phrase must appear to count as a repetition.

    Returns:
    list[str]: the most repeated phrase (its n words, lowercase, joined by spaces) if it
        appears at least min_repeats times; [] otherwise.

    Steps:
    1. First, split the lowercased text into words with re.findall(r"\\w+", ...).
    2. Then, count every run of n consecutive words (the n-grams) with a Counter.
    3. Finally, take the most common one and return it in a list if its count reaches
       min_repeats.

    A small model with greedy decoding can get stuck in a loop and write the same
    sentence until it runs out of tokens. Eight words is long enough that ordinary
    phrasing ("if you have any questions") doesn't repeat by chance, and three times
    rules out a phrase used once in the body and once in the closing.

    Example:
    >>> repetitions("Please contact our support team for help. " * 4)
    ['please contact our support team for help please']
    >>> repetitions("Please contact our support team for help. " * 3)     # only 2 full runs
    []
    >>> repetitions("Thank you for contacting us. Thank you for your patience.")
    []
    """
    # TODO (Part D): the most frequent n-word phrase, if it repeats enough.
    # 1. words = re.findall(r"\w+", _text(text).lower())
    # 2. grams = Counter(" ".join(words[i : i + n]) for i in range(len(words) - n + 1))
    # 3. return [g for g, k in grams.most_common(1) if k >= min_repeats]
    # Take into account that:
    #   - A reply shorter than n words has no n-grams: range() is empty, the Counter too,
    #     and the answer is [].
    words = re.findall(r"\w+", _text(text).lower())
    grams = Counter(" ".join(words[i : i + n]) for i in range(len(words) - n + 1))
    return [g for g, k in grams.most_common(1) if k >= min_repeats]


#  5. Answer to the wrong intent
class IntentCentroids:
    """
    Nearest-centroid intent classifier over TF-IDF: each intent is the mean
    TF-IDF vector of its training responses, and a reply gets the intent of
    the closest centroid (cosine similarity).
    """

    def fit(self, responses, intents):
        """
        Fit TF-IDF on the reference replies and build one normalized centroid per intent.

        Args:
        - responses: the training replies.
        - intents: the intent of each reply, in the same order.

        Returns:
        self, with three attributes: self.vectorizer (the fitted TfidfVectorizer),
            self.intents (the sorted distinct intents, a numpy array) and self.centroids
            (a dense array of shape (n_intents, vocabulary size), one unit-length row
            per intent, in the order of self.intents).

        Steps:
        1. First, fit a TfidfVectorizer on the replies (pass them through _text).
        2. Then, self.intents = np.unique(intents).
        3. Then, for each intent, the mean of the TF-IDF rows of its replies; stack them.
        4. Finally, normalize each centroid to length 1 and return self.

        Normalizing the centroids is what makes `similarities` a cosine: a plain dot
        product would favour the intents whose replies are longer.

        Choosing the vectorizer is part of the work. The test asks for more than 95% of
        the val references classified as their own intent. Plain single words land right
        at that bar, because many intents share their words ("card", "account",
        "cancel"); try counting pairs of words too (ngram_range) and compare.

        Example:
        >>> c = IntentCentroids().fit(["Activate your card in the app.", "Block your card."],
        ...                           ["activate_card", "block_card"])
        >>> c.intents.tolist(), c.centroids.shape[0]
        (['activate_card', 'block_card'], 2)
        """
        # TODO (Part D): one normalized TF-IDF centroid per intent.
        # 1. self.vectorizer = TfidfVectorizer(...);
        #    X = self.vectorizer.fit_transform([_text(r) for r in responses])
        # 2. intents = np.asarray(intents); self.intents = np.unique(intents)
        # 3. np.vstack([np.asarray(X[intents == i].mean(axis=0)) for i in self.intents])
        # 4. self.centroids = normalize(that); return self
        # Take into account that:
        #   - X is sparse and .mean(axis=0) returns a numpy matrix; np.asarray turns it
        #     into an array so vstack and the products in similarities behave.
        #   - Return self, so IntentCentroids().fit(...) can be assigned in one line.
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        X = self.vectorizer.fit_transform([_text(r) for r in responses])
        intents = np.asarray(intents)
        self.intents = np.unique(intents)
        means = [np.asarray(X[intents == i].mean(axis=0)) for i in self.intents]
        self.centroids = normalize(np.vstack(means))
        return self

    def similarities(self, texts):
        """
        (n_texts, n_intents) cosine similarity to each centroid.

        Args:
        - texts: the replies to compare.

        Returns:
        np.ndarray of shape (len(texts), len(self.intents)): row i, column j is the cosine
            between text i and the centroid of self.intents[j]. A text with no word of
            the vocabulary gets a row of zeros.

        Steps:
        1. First, transform the texts with the fitted vectorizer and normalize each row.
        2. Finally, multiply by the transposed centroids and return it as an array.

        `predict` and `wrong_intent` are built on this, and so are the reply intent
        metric and the evaluation's reply criterion.

        Example:
        >>> c = IntentCentroids().fit(["Activate your card in the app.", "Block your card."],
        ...                           ["activate_card", "block_card"])
        >>> c.similarities(["Open the app to activate it.", "Zzzz."]).shape
        (2, 2)
        >>> c.predict(["Open the app to activate it."]).tolist()
        ['activate_card']
        """
        # TODO (Part D): cosine of each text with each centroid.
        # 1. X = normalize(self.vectorizer.transform([_text(t) for t in texts]))
        # 2. return np.asarray(X @ self.centroids.T)
        # Take into account that:
        #   - transform, never fit_transform: refitting would change the vocabulary and
        #     the columns would no longer line up with the centroids.
        X = normalize(self.vectorizer.transform([_text(t) for t in texts]))
        return np.asarray(X @ self.centroids.T)

    def predict(self, texts):
        """Intent whose centroid is most similar to each text."""
        return self.intents[self.similarities(texts).argmax(axis=1)]

    def wrong_intent(self, text, intent):
        """
        [{predicted, margin}] if the reply is closer to another intent's centroid.
        margin is how much closer: near 0 is a near-tie, large is a clear miss.
        A reply with no words in common with any centroid also fails, with
        predicted None: nothing shows it answers the intent.
        """
        sims = self.similarities([text])[0]
        if sims.max() <= 0:
            return [{"predicted": None, "margin": 0.0}]
        predicted = self.intents[sims.argmax()]
        if predicted == intent:
            return []
        own = sims[self.intents == intent][0] if intent in self.intents else 0.0
        return [
            {"predicted": str(predicted), "margin": round(float(sims.max() - own), 4)}
        ]


#  Running every check
CHECKS = {
    "bracket_placeholders": bracket_placeholders,
    "invented_contacts": invented_contacts,
    "script_change": script_change,
    "repetitions": repetitions,
}


def run_checks(replies, intents, centroids=None, vocabulary=None):
    """
    One dict per reply: {failure name: evidence list}.
    intents are the ones the generator was asked to answer.
    wrong_intent needs centroids; invented_placeholders needs the vocabulary.
    """
    results = []
    for reply, intent in zip(replies, intents):
        r = {name: check(reply) for name, check in CHECKS.items()}
        if vocabulary is not None:
            r["invented_placeholders"] = invented_placeholders(reply, vocabulary)
        if centroids is not None:
            r["wrong_intent"] = centroids.wrong_intent(reply, intent)
        results.append(r)
    return results


def failure_summary(results):
    """Number of replies with each failure."""
    names = results[0].keys() if results else []
    return {name: sum(1 for r in results if r[name]) for name in names}


def _severity(name, evidence):
    return evidence[0]["margin"] if name == "wrong_intent" else len(evidence)


def worst_examples(results, replies, intents, k=5):
    """For each failure, the k worst replies: most evidence, or the clearest wrong intent."""
    examples = {}
    for name in results[0].keys() if results else []:
        flagged = [i for i, r in enumerate(results) if r[name]]
        flagged.sort(key=lambda i: _severity(name, results[i][name]), reverse=True)
        examples[name] = [
            {
                "index": i,
                "intent": intents[i],
                "evidence": results[i][name],
                "reply": replies[i],
            }
            for i in flagged[:k]
        ]
    return examples


def save_failure_examples(examples, system):
    """Write a system's worst failure examples to the reports directory."""
    path = REPORTS_DIR / f"failure_examples_{system}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(examples, f, indent=2, ensure_ascii=False)
    log.info(f"Saved worst examples to {path}")


def _text(value):
    return value if isinstance(value, str) else ""
