# Sprint Project: Fintech AI Pipeline

## What you are building

A bank receives thousands of support messages a day. You will build the pipeline that reads each one, decides what it is about and sends it to the right place: a human, the credit team or an automatic reply.

Each kind of ticket needs a different model:

| Example message | What it needs | Model you train |
|---|---|---|
| "My card was stolen, block it now" | **Intent classification**: which of 26 intents is this, and how sure are we? | DistilBERT, fine-tuned (Part C) |
| "I'd like to borrow $15,000 for a car" | **Tabular risk model**: probability of default, then approve or reject at a cost-based threshold | PyTorch MLP (Part B) |
| "How do I activate my new card?" | **Text generation**: a reply with `{{placeholders}}` the bank's backend fills in later | Qwen2.5-0.5B with LoRA (Part D) |

A **router** (Part E) runs the classifier and applies three rules:

```
query ──> DistilBERT ──> (intent, confidence)
                              │
              route()  (scripts/routing_and_eval.py)
              ├─ confidence < 0.40 or intent human_agent ──> customer_human_queue (a person reads it)
              ├─ intent apply_for_loan ──> extract amount ──> credit MLP ──> financial_queue (APPROVE / REJECT)
              └─ anything else ──> Qwen + LoRA ──> pre-response with {{placeholders}} ──> automated_it_queue
```

The data is a single file, `data/banking.csv`: 25,545 customer messages, each with its intent and a reference reply, and for 859 of the loan requests, 19 credit features and whether the customer defaulted. The README describes every column.

## How the work is organized

- You only write code where there is a `# TODO`. The modules, signatures and imports already exist.
- Every function you complete has a **docstring with an example** and **numbered steps**, and a `# TODO` comment with the details and the usual mistake. Read both before writing anything.
- **Tests are the acceptance criteria.** When a part's test file passes, that part is done.
- Until you finish a function, anything that calls it stops with `NotImplementedError` and the name of the part and the file. That is expected.
- The module docstring at the top of each file says what you write and what is **given as is**. Read the given functions too: your code calls them, and the router uses the same ones.
- `main_notebook.ipynb` runs the parts in order: it builds the splits, trains the models, compares them and saves the reports in `output/reports/`. It also runs each part's tests.

## Setup

The training in Parts C and D needs a GPU. Run the notebook in **Google Colab with a T4** (`Runtime → Change runtime type → T4 GPU`):

1. Upload this folder to your Google Drive.
2. Open `main_notebook.ipynb` in Colab and change the `%cd` cell in Setup to the folder where you put it.
3. Run the Setup cells: they mount Drive, install `requirements.txt` and check the GPU.

Everything else (writing the code, the tests, Parts A, B and E) also works on your own machine, on CPU:

```console
$ python -m venv .venv
$ source .venv/bin/activate          # Windows: .venv\Scripts\activate
$ pip install -r requirements.txt
```

Use Python 3.11 or later. Run every command from the project root (the folder with `pytest.ini`).

## How to run the tests

While working on a part, run **only that part's tests**, so the output stays short:

```console
$ pytest tests/test_data_preparation.py -q
```

To see overall progress (only the pass/fail count, no tracebacks):

```console
$ pytest -q --tb=no --no-summary
```

At the start almost everything fails. That is normal. **Do Part A first**: the shared fixtures in `tests/conftest.py` build the splits with your `create_splits` and `extract_credit_subsets`, so until they work, most tests of the other parts can't even start.

| Part | File(s) you complete | Tests |
|---|---|---|
| A. Data preparation | `scripts/data_preparation.py` | `tests/test_data_preparation.py` |
| B. Credit risk model | `scripts/credit_mlp.py` | `tests/test_credit_mlp.py` |
| C. Intent classification | `scripts/triage_distilbert.py` | `tests/test_distilbert_triage.py` |
| D. Reply generation | `scripts/reply_base_model.py`, `scripts/reply_finetuning.py`, `scripts/failure_checks.py` | `tests/test_reply_generation.py`, `tests/test_failure_checks.py` |
| E. Routing | `scripts/routing_and_eval.py` | `tests/test_routing.py` |
| Evaluation | nothing to write | `python evaluation/run.py` |

The tests don't need a GPU or the trained models: they use small models and fake predictions. `tests/test_distilbert_triage.py` downloads the `distilbert-base-uncased` tokenizer the first time.

---

## Part A: Data preparation (`scripts/data_preparation.py`)

**Idea:** every model in this project is trained on one split and scored on another. If a row is in both, the score is a lie. You make the splits once, stratified so all 26 intents keep their share, and with a fixed seed so they are the same every time anyone rebuilds them.

Complete these 3 functions:

1. **`create_splits(df)`**: two stratified `train_test_split` calls, 80/20 and then 90/10 of the 80, so train / val / test are about 72 / 8 / 20.
2. **`extract_credit_subsets(train, val, test)`**: from **each** split, the `apply_for_loan` rows with complete credit features, keeping only the instruction, the 19 features and the target.
3. **`stratified_sample(df, n_per_intent=2)`**: the same 2 rows of every intent each time. Part D compares three systems on this sample.

`write_splits()` (given) calls the first two, checks there is no leakage and writes the six CSVs to `data/`:

```console
$ python scripts/data_preparation.py
```

✅ `pytest tests/test_data_preparation.py -q`

---

## Part B: Credit risk model (`scripts/credit_mlp.py`)

**Idea:** for a loan request, predict the probability that the customer defaults. A probability is not a decision: you still need a threshold. Approving a loan that defaults costs **5 times** as much as rejecting a customer who would have paid (`COST_APPROVE_DEFAULT` and `COST_REJECT_GOOD`), so the right threshold is the one that minimizes that cost, not 0.5.

Complete, in this order:

1. **`CreditMLP.__init__` and `forward`**: two hidden layers (128 and 64) with ReLU and dropout, one logit out, no sigmoid.
2. **`train_mlp(...)`**: Adam, a `BCEWithLogitsLoss` weighted for the minority class (`pos_weight`), mini-batches and early stopping on the validation loss, keeping the best weights.
3. **`expected_cost(y_true, y_pred, ...)`**: the average cost per applicant of the two kinds of error.
4. **`choose_threshold(y_true, y_proba, ...)`**: try every probability the model produced (plus 1.0, "approve everyone") and keep the cheapest.

Already written, worth reading: `prepare_data()` (the scaler is fit on train only), `predict_proba()`, and `save_credit_model()` / `load_credit_model()`, which store the model, the scaler and the threshold together. The router needs all three.

In the notebook, choose the threshold on `credit_val` and report on `credit_test`. Compare your expected cost with "approving everyone": a model that can't beat that isn't worth deploying.

✅ `pytest tests/test_credit_mlp.py -q`

---

## Part C: Intent classification (`scripts/triage_distilbert.py`)

**Idea:** a small transformer, fine-tuned, is fast and very accurate at telling 26 intents apart. Its softmax probability is the router's **confidence**, and below 0.40 the ticket goes to a human. That rule only helps if low confidence really means "probably wrong", so you check it.

Complete these 4 functions:

1. **`prepare_datasets(train_df, val_df, label_encoder)`**: pandas to Hugging Face `Dataset`s with exactly two columns, `text` and `label`.
2. **`compute_hf_metrics(eval_pred)`**: accuracy and macro-F1 from the logits. The Trainer calls it after every epoch.
3. **`train_distilbert(...)`**: tokenizer, model with `id2label`/`label2id`, `TrainingArguments`, `Trainer`, train, save to `output/models/distilbert_triage/`. The hyperparameters are the constants at the top of the file.
4. **`accuracy_by_confidence(confidences, is_correct, bins)`**: accuracy per confidence bin. Bins are left-closed, like the router's rule.

Already written: `tokenize_function()`, `predict_intents()` (the router uses it too) and `evaluate_distilbert()`.

`train_distilbert` needs the GPU: run it from the notebook (about 5 to 10 minutes on a T4). After training, look at the table of accuracy by confidence: is 0.40 a sensible threshold for your model?

✅ `pytest tests/test_distilbert_triage.py -q` (the tests use a tiny random model, so they run without training)

---

## Part D: Reply generation (`scripts/reply_base_model.py`, `scripts/reply_finetuning.py`, `scripts/failure_checks.py`)

**Idea:** the model never writes real customer data. It writes a *pre-response* with placeholders like `{{Customer Support Phone Number}}`, and the bank's backend fills them in from its database. You compare three systems on the same 52 queries (Part A's sample): a **template** baseline, the **base Qwen**, and **Qwen + LoRA** after you fine-tune it. Then you look at *how* replies fail.

There are three files. Do them in this order.

### D.1 Failure detectors (`failure_checks.py`)

One small function per failure. Each returns the evidence it found, or `[]` if the reply is clean:

1. **`invented_contacts(text)`**: concrete phone numbers, emails, URLs or card numbers. You write the regex. The hard part is what must **not** match: amounts, dates, times, placeholders.
2. **`script_change(text)`**: letters from a non-Latin alphabet. Accents and emoji are fine.
3. **`repetitions(text, n=8, min_repeats=3)`**: the same 8 words in a row, 3 or more times.
4. **`IntentCentroids.fit` and `.similarities`**: each intent becomes the mean TF-IDF vector of its training replies; a reply belongs to the intent whose centroid is closest. You choose the vectorizer: the test needs more than 95% of the val references right.

The two placeholder checks (`bracket_placeholders`, `invented_placeholders`) are given, in `reply_base_model.py`.

> The fixture in `tests/fixtures/failure_cases.json` is a handful of **public examples**. Grading runs the same tests on a larger fixture with replies you haven't seen. Write the rule, not the examples, and check that your detectors don't flag the dataset's own replies.

✅ `pytest tests/test_failure_checks.py -q`

### D.2 Metrics and baseline (`reply_base_model.py`)

1. **`placeholder_fidelity(generated, reference, vocabulary)`**: sort the reply's placeholders into matched, missing, extra and invented.
2. **`placeholder_metrics(generated, references, vocabulary)`**: add those up over all the replies, including the placeholder recall.
3. **`intent_similarity(generated, intents, reference_df)`**: TF-IDF cosine to the closest reference of the same intent.
4. **`reply_intent_accuracy(generated, intents, centroids)`**: share of replies whose nearest centroid is their own intent. It uses your `IntentCentroids`.
5. **`template_retrieval(train_df, sample_df)`**: the baseline, the first training reply of the same intent.

Already written: the placeholder parsing, the prompt, `load_base_model()`, `generate_reply()` (the router uses it too) and `evaluate_model_replies()`, which calls your metrics.

✅ `pytest tests/test_reply_generation.py -q`

### D.3 LoRA fine-tuning (`reply_finetuning.py`)

1. **`prepare_training_data(train_df)`**: one chat conversation per training row: the prompt as the user turn, the reference reply as the assistant turn.
2. **`finetune_qwen(training_data, output_dir, ...)`**: a `LoraConfig` on the attention projections, `get_peft_model`, and TRL's `SFTTrainer`. Save the adapter to `output/models/qwen_lora/`.

This needs the GPU and is the longest step of the project. Run it from the notebook.

### D.4 Compare and read

The notebook evaluates the three systems, prints the comparison table, runs the detectors on every reply and saves the worst examples to `output/reports/failure_examples_<system>.json`. **Open those files and read the replies.** Then answer the questions in the "Reading the comparison" cell of the notebook.

---

## Part E: Routing (`scripts/routing_and_eval.py`)

**Idea:** put it all together. The router gets **only the query**, never the true intent, exactly as in production.

Complete these 2 functions:

1. **`extract_amount(text)`**: the first dollar amount in the query (`$8,000.00`, `$5000`, `50000 dollars`), without commas, or 10,000 if there is none.
2. **`route(query, threshold=0.40)`**: the three rules, in this order:
   - confidence below the threshold, or intent `human_agent` → `human_handoff` / `customer_human_queue`;
   - intent `apply_for_loan` → `evaluate_credit(query)` → `credit_evaluation` / `financial_queue`;
   - anything else → `generate_agent_reply(intent, query)` → `agent_reply` / `automated_it_queue`.

   The docstring has the exact keys and response texts of each path. Keep them exact: the evaluation reads them.

Already written: loading the three models, `predict_intent()`, and `evaluate_credit()`, which looks the applicant up in `banking.csv`, sends any amount above `MAX_LOAN_AMOUNT` ($40,000) to manual review, and otherwise scores the profile with your MLP and threshold.

✅ `pytest tests/test_routing.py -q` (it replaces DistilBERT and Qwen with fakes; one test needs your Part B)

Then run the Part E cells of the notebook to route a few real queries from `test.csv` end to end.

---

## Evaluation

Your pipeline is graded on 52 **new** customer queries, two per intent, written for this evaluation: they are not rows of `banking.csv`. They are in `evaluation/queries.json`, without their intents.

When all five parts are done and the models are trained, run the last cell of the notebook, or:

```console
$ python evaluation/run.py
```

- It needs `output/models/` (DistilBERT, the Qwen LoRA adapter and the credit MLP) and the base Qwen in the Hugging Face cache. It runs offline and stops if a model is missing.
- It takes about 20 minutes on CPU, less on a GPU.
- It writes `evaluation/results.jsonl` and `evaluation/results.meta.json`. It won't overwrite an earlier run: pass `--output` with a new name, or move the old file.

Each row is tied to its query's ID and text, so a results file can't be edited by hand. The criteria and their minimums are in the README, section [Evaluation](README.md#evaluation): intent accuracy, routing, structural failures in the replies, whether each reply answers its intent, and the loan amounts.

---

## Submission

The code is done when every test passes:

```console
$ pytest -q
```

Hand in the project folder with:

- [ ] Your code in `scripts/`, with every `# TODO` completed and all tests passing.
- [ ] `main_notebook.ipynb`, run from top to bottom, **with its outputs**.
- [ ] Your answers in the "Reading the comparison" cell of the notebook.
- [ ] The "Results" section of `README.md` filled in with your numbers.
- [ ] `output/reports/`: the JSON reports the notebook writes, including the `failure_examples_*.json` files.
- [ ] `evaluation/results.jsonl` and `evaluation/results.meta.json` from your final models.
- [ ] Keep `output/models/` until the grades are out: the evaluation may be re-run on your models.

**How it is graded.**

1. The tests in `tests/` run against your code, with a larger, unseen fixture for the failure detectors.
2. Your `results.jsonl` must reach every minimum in the README's evaluation table.
3. Your notebook, answers and Results section are read.

---

## File reference

| File | What it is | Do you edit it? |
|---|---|---|
| `scripts/utils.py` | Paths, the credit feature list, seeding, logging, `save_report()` | No, but read it |
| `scripts/data_preparation.py` | Splits and the credit subsets | **Part A** |
| `scripts/credit_mlp.py` | MLP, training, cost-based threshold, save/load | **Part B** |
| `scripts/triage_distilbert.py` | DistilBERT fine-tuning and evaluation | **Part C** |
| `scripts/failure_checks.py` | Failure detectors and intent centroids | **Part D** |
| `scripts/reply_base_model.py` | Base Qwen, reply metrics, template baseline | **Part D** |
| `scripts/reply_finetuning.py` | LoRA fine-tuning | **Part D** |
| `scripts/routing_and_eval.py` | Model loading, credit evaluation, the router | **Part E** (`route`, `extract_amount`) |
| `tests/` | The acceptance tests | No |
| `evaluation/run.py` | Runs the evaluation queries through `route()` | No |
| `main_notebook.ipynb` | Runs every part in order | Run it; write your answers in it |

Running the project creates the split CSVs in `data/`, the models in `output/models/` and the reports in `output/reports/`. `python scripts/data_preparation.py` rebuilds the CSVs at any time.
