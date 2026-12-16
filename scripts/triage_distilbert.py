"""
triage_distilbert.py — DistilBERT Fine-Tuning for Intent Triage

Fine-tunes distilbert-base-uncased for 26-class intent classification.

Part C. You write `prepare_datasets`, `compute_hf_metrics`, `train_distilbert` and
`accuracy_by_confidence`.
Given as is: the config constants, `compute_classification_metrics`,
`tokenize_function`, `predict_intents` (the router calls this same function, so the
evaluation measures what production does) and `evaluate_distilbert`.

Requires: GPU (T4 or better)
"""

import time
from itertools import pairwise

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    f1_score,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from utils import MODELS_DIR, RANDOM_SEED, setup_logging

# Config
MODEL_NAME = "distilbert-base-uncased"
NUM_EPOCHS = 3
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
MAX_SEQ_LENGTH = 128


def compute_classification_metrics(y_true, y_pred) -> dict:
    """Accuracy, macro-F1 and weighted-F1 of the predictions."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
    }


log = setup_logging("triage")


# Dataset preparation
def prepare_datasets(train_df, val_df, label_encoder):
    """
    Convert pandas DataFrames to HuggingFace Datasets.

    Args:
    - train_df, val_df: splits with "instruction" and "intent" columns.
    - label_encoder: a LabelEncoder already fit on the 26 intent names.

    Returns:
    (train_dataset, val_dataset): two `datasets.Dataset` with exactly two columns,
        "text" (the instruction) and "label" (the intent as an integer id).

    Steps:
    1. First, copy both DataFrames, so the caller's ones don't get a new column.
    2. Then, add a "label" column with label_encoder.transform(df["intent"]).
    3. Then, keep only "instruction" and "label", renaming "instruction" to "text".
    4. Finally, convert each with Dataset.from_pandas(..., preserve_index=False).

    The Trainer feeds every column of the dataset to the model. "label" is the name
    it looks for to compute the loss, and "text" is what `tokenize_function` reads.
    Any other column (intent, category, the pandas index) would get in the way.

    Example:
    >>> train_ds, val_ds = prepare_datasets(train_df, val_df, label_encoder)
    >>> train_ds.column_names
    ['text', 'label']
    >>> "label" in train_df.columns
    False
    """
    # TODO (Part C): from pandas to Hugging Face datasets.
    # 1. train_df = train_df.copy(), and the same for val_df.
    # 2. df["label"] = label_encoder.transform(df["intent"])
    # 3. df[["instruction", "label"]].rename(columns={"instruction": "text"})
    # 4. Dataset.from_pandas(that, preserve_index=False), for both splits.
    # Take into account that:
    #   - Without preserve_index=False the dataset gets an extra "__index_level_0__"
    #     column with the pandas index.
    #   - Use the same label_encoder for both splits, or label 3 in train and label 3
    #     in val would be different intents.
    def _to_dataset(df: pd.DataFrame) -> Dataset:
        df = df.copy()
        df["label"] = label_encoder.transform(df["intent"])
        df = df[["instruction", "label"]].rename(columns={"instruction": "text"})
        return Dataset.from_pandas(df, preserve_index=False)

    return _to_dataset(train_df), _to_dataset(val_df)


def tokenize_function(examples, tokenizer):
    """Tokenize text for DistilBERT."""
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
    )


# Metrics callback
def compute_hf_metrics(eval_pred):
    """
    Compute metrics for the HuggingFace Trainer.

    Args:
    - eval_pred: a (logits, labels) tuple. logits has shape (n, num_labels), one row
      of raw scores per example; labels has shape (n,).

    Returns:
    dict with "accuracy" and "macro_f1".

    Steps:
    1. First, unpack eval_pred and take the predicted class of each row: the argmax of
       its logits.
    2. Finally, compute the accuracy and the macro-F1 of those predictions against the
       labels with sklearn.

    The Trainer calls this after every evaluation and logs what it returns, and
    `train_distilbert` keeps the epoch with the best "macro_f1". So the key names
    matter. Macro-F1 averages the F1 of each intent with the same weight, so an intent
    the model always gets wrong pulls it down even if that intent is rare.

    Example:
    Three right out of four:

    >>> logits = np.array([[2.0, 0.1, 0.1], [0.1, 2.0, 0.1], [0.1, 0.1, 2.0], [2.0, 0.1, 0.1]])
    >>> compute_hf_metrics((logits, np.array([0, 1, 2, 1])))["accuracy"]
    0.75
    """
    # TODO (Part C): metrics from the logits.
    # 1. predictions, labels = eval_pred; preds = np.argmax(predictions, axis=-1)
    # 2. return {"accuracy": accuracy_score(labels, preds),
    #            "macro_f1": f1_score(labels, preds, average="macro", zero_division=0)}
    # Take into account that:
    #   - The argmax goes over the last axis (the classes), not over the examples.
    #   - No softmax needed: it doesn't change which class has the highest score, and
    #     logits can be negative.
    predictions, labels = eval_pred
    preds = np.argmax(predictions, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


# Training
def train_distilbert(train_dataset, val_dataset, num_labels, label_encoder):
    """
    Fine-tune DistilBERT with HuggingFace Trainer.

    Args:
    - train_dataset, val_dataset: the datasets from `prepare_datasets`.
    - num_labels: number of intents (26).
    - label_encoder: the encoder used to build the labels; its classes_ give the names.

    Returns:
    (trainer, tokenizer, model, train_time): the Trainer after training (its .model has
        the best epoch's weights), the tokenizer, the model and the time in seconds.

    Steps:
    1. First, load the tokenizer and an AutoModelForSequenceClassification from
       MODEL_NAME with num_labels outputs.
    2. Then, set model.config.id2label ({0: "activate_card", ...}) and label2id (the
       reverse) from label_encoder.classes_.
    3. Then, tokenize both datasets with `tokenize_function` through .map(batched=True).
    4. Then, build the TrainingArguments: output_dir = MODELS_DIR / "distilbert_triage",
       the epochs, batch size and learning rate from the constants at the top of the file,
       evaluation and saving every epoch, and keep the best model by "macro_f1".
    5. Then, build the Trainer with the model, the arguments, both tokenized datasets,
       compute_metrics=compute_hf_metrics and processing_class=tokenizer, and train it.
    6. Finally, save the model and the tokenizer to output_dir, log the time and return.

    The router and `predict_intents` turn a predicted class id into an intent name with
    model.config.id2label. If you skip step 2, the saved model predicts "LABEL_7"
    instead of "check_fees", and every route() call afterwards is wrong.

    Example:
    >>> trainer, tokenizer, model, secs = train_distilbert(train_ds, val_ds, 26, label_encoder)
    >>> model.config.id2label[0]
    'activate_card'
    >>> (MODELS_DIR / "distilbert_triage" / "config.json").exists()
    True
    """
    # TODO (Part C): fine-tune DistilBERT with the Hugging Face Trainer.
    # 1. AutoTokenizer.from_pretrained(MODEL_NAME);
    #    AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=num_labels)
    # 2. model.config.id2label = {i: l for i, l in enumerate(label_encoder.classes_)},
    #    and label2id the other way round.
    # 3. ds.map(lambda x: tokenize_function(x, tokenizer), batched=True) for both.
    # 4. TrainingArguments(output_dir=..., num_train_epochs=NUM_EPOCHS,
    #    per_device_train_batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE,
    #    eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
    #    metric_for_best_model="macro_f1", greater_is_better=True, seed=RANDOM_SEED,
    #    fp16=True, report_to="none", save_total_limit=2)
    # 5. Trainer(...); trainer.train(), timed with time.time().
    # 6. trainer.save_model(output_dir); tokenizer.save_pretrained(output_dir)
    # Take into account that:
    #   - load_best_model_at_end needs eval_strategy and save_strategy to match.
    #   - Save to exactly MODELS_DIR / "distilbert_triage": the router and
    #     evaluation/run.py load it from there.
    #   - fp16=True needs a GPU. On CPU it fails; set it to torch.cuda.is_available().
    output_dir = str(MODELS_DIR / "distilbert_triage")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=num_labels
    )
    model.config.id2label = {i: str(l) for i, l in enumerate(label_encoder.classes_)}
    model.config.label2id = {l: i for i, l in model.config.id2label.items()}

    train_tok = train_dataset.map(
        lambda x: tokenize_function(x, tokenizer), batched=True
    )
    val_tok = val_dataset.map(lambda x: tokenize_function(x, tokenizer), batched=True)

    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        seed=RANDOM_SEED,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        compute_metrics=compute_hf_metrics,
        processing_class=tokenizer,
    )

    start = time.time()
    trainer.train()
    train_time = time.time() - start

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    log.info(f"Trained DistilBERT in {train_time:.0f}s, saved to {output_dir}")
    return trainer, tokenizer, trainer.model, train_time


# Evaluation
# Confidence bins, finer around the router's 0.40 threshold. Left-closed, like
# the router's rule: confidence < 0.40 goes to a human.
CONFIDENCE_BINS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9, 1.0]


def predict_intents(model, tokenizer, texts, batch_size=64):
    """
    Predict the intent of each text with a fine-tuned model.
    The router uses this same function, so evaluation measures what production does.

    Returns:
        (pred_intents: list[str], confidences: np.ndarray), confidence = top softmax probability
    """
    model.eval()
    device = next(model.parameters()).device
    intents, confidences = [], []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(
            list(texts[i : i + batch_size]),
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(**batch).logits, dim=-1)
        conf, idx = probs.max(dim=-1)
        intents += [model.config.id2label[j] for j in idx.tolist()]
        confidences += conf.tolist()
    return intents, np.array(confidences)


def evaluate_distilbert(model, tokenizer, df):
    """
    Predict every instruction of df and compare with its intent.

    Returns:
        (results DataFrame with pred_intent, confidence and is_correct;
         latency in ms per ticket)
    """
    start = time.time()
    pred_intents, confidences = predict_intents(
        model, tokenizer, df["instruction"].tolist()
    )
    latency = (time.time() - start) / len(df) * 1000

    results = df.copy()
    results["pred_intent"] = pred_intents
    results["confidence"] = confidences
    results["is_correct"] = results["intent"] == results["pred_intent"]
    return results, latency


def accuracy_by_confidence(confidences, is_correct, bins=CONFIDENCE_BINS):
    """
    Accuracy of the predictions in each confidence bin [lo, hi); the last bin includes 1.0.
    Shows whether the confidence means anything: if the router's threshold is
    right, accuracy should be low below it and high above it.

    Args:
    - confidences: the top softmax probability of each prediction.
    - is_correct: whether each prediction was right.
    - bins: the bin edges, ascending. Each consecutive pair (lo, hi) is one bin.

    Returns:
    DataFrame with one row per bin and columns "bin" (a label like "[0.40, 0.50)",
        the last one closed: "[0.90, 1.00]"), "n" (predictions in the bin) and
        "accuracy" (share of them that are right, NaN for an empty bin).

    Steps:
    1. First, convert both inputs to numpy arrays (is_correct as bool).
    2. Then, for each consecutive pair (lo, hi) of bins, select the predictions with
       lo <= confidence < hi, or lo <= confidence <= hi for the last bin.
    3. Then, record the label, how many there are and their accuracy.
    4. Finally, return the rows as a DataFrame.

    The bins are left-closed, like the router's rule: a ticket with confidence exactly
    0.40 is not "below 0.40", so it is routed automatically and belongs to the bin that
    starts at 0.40. Closing the last bin on the right keeps confidence 1.0 from falling
    out of every bin.

    Example:
    >>> t = accuracy_by_confidence([0.10, 0.35, 0.40, 0.95, 1.00],
    ...                            [False, True, True, True, False], bins=[0.0, 0.4, 1.0])
    >>> t["bin"].tolist(), t["n"].tolist(), t["accuracy"].tolist()
    (['[0.00, 0.40)', '[0.40, 1.00]'], [2, 3], [0.5, 0.6666666666666666])
    """
    # TODO (Part C): accuracy per confidence bin.
    # 1. confidences = np.asarray(confidences); is_correct = np.asarray(is_correct, dtype=bool)
    # 2. for k, (lo, hi) in enumerate(pairwise(bins)): the last bin is k == len(bins) - 2.
    #    mask = (confidences >= lo) & (confidences < hi), or <= hi for the last bin.
    # 3. {"bin": f"[{lo:.2f}, {hi:.2f}" + ("]" if last else ")"), "n": int(mask.sum()),
    #     "accuracy": float(is_correct[mask].mean()) if mask.any() else float("nan")}
    # 4. return pd.DataFrame(rows)
    # Take into account that:
    #   - The mean of an empty array warns and returns NaN; check mask.any() first and
    #     write float("nan") yourself.
    #   - The tests compare the bin labels as strings, brackets included.
    confidences = np.asarray(confidences)
    is_correct = np.asarray(is_correct, dtype=bool)

    rows = []
    for k, (lo, hi) in enumerate(pairwise(bins)):
        last = k == len(bins) - 2
        below_hi = confidences <= hi if last else confidences < hi
        mask = (confidences >= lo) & below_hi
        rows.append(
            {
                "bin": f"[{lo:.2f}, {hi:.2f}" + ("]" if last else ")"),
                "n": int(mask.sum()),
                "accuracy": float(is_correct[mask].mean())
                if mask.any()
                else float("nan"),
            }
        )
    return pd.DataFrame(rows)
