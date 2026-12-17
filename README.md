<p align="center">
  <img src="images/cover.png" alt="Fintech AI Pipeline: each support message goes to a human agent, a credit model or a fine-tuned LLM" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-0C2624?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/PyTorch-MLP-0C2624?logo=pytorch&logoColor=FF8A6B" alt="PyTorch">
  <img src="https://img.shields.io/badge/DistilBERT-fine--tuned-0C2624?logo=huggingface&logoColor=F2C14E" alt="DistilBERT">
  <img src="https://img.shields.io/badge/Qwen2.5--0.5B-LoRA-0C2624?logo=huggingface&logoColor=F2C14E" alt="Qwen2.5 with LoRA">
</p>

# Fintech AI Pipeline

A bank gets thousands of support messages a day, and they don't all need the same thing. A question about activating a card can be answered automatically. A loan request needs a risk assessment. Someone asking for a person should get one.

This project reads each message, classifies it into one of **26 intents**, and sends it down one of three paths, each with the model that fits the job.

| | Result on held-out test data |
| :--- | :--- |
| **Intent classification** | **99.8%** accuracy over 5,109 messages, at 0.4 ms per message on a T4 GPU |
| **Credit decisions** | **67% lower** expected cost than approving every loan (0.346 vs. 1.064 per applicant) |
| **Reply generation** | LoRA lifts replies on the right intent from **71% to 96%**, training only 0.22% of Qwen's weights |
| **Full pipeline** | **52 of 52** new queries answered without errors, **96%** routed to the right place |

[How it works](#how-it-works) · [Results](#results) · [Run it](#getting-started) · [Dataset](#dataset) · [Components](#pipeline-components) · [Evaluation](#evaluation)

---

## How it works

<p align="center">
  <img src="images/flow.png" alt="DistilBERT classifies each message. Below 0.40 confidence, or when the customer asks for a person, it goes to a human agent. Loan requests go to a PyTorch MLP that recommends approve or reject. Everything else goes to Qwen with LoRA, which drafts a reply whose placeholders the backend fills." width="100%">
</p>

Three decisions shape the design:

- **When in doubt, ask a human.** Below 40% confidence a person reads the ticket. That check runs first, so a loan request the classifier is unsure about never reaches the credit model.
- **The LLM never writes customer data.** It writes `{{Customer Support Phone Number}}`, and the bank's backend fills in the real value. Automatic detectors flag replies with made-up phone numbers, links or emails.
- **Mistakes have a price.** Approving a loan that defaults costs 5 times as much as rejecting a good customer, so the approval threshold minimizes that cost instead of defaulting to 0.5.

| Layer | Model | Code |
| :--- | :--- | :--- |
| Intent classification | Fine-tuned `distilbert-base-uncased` | [`triage_distilbert.py`](scripts/triage_distilbert.py) |
| Credit risk | PyTorch MLP on 19 features | [`credit_mlp.py`](scripts/credit_mlp.py) |
| Reply generation | `Qwen2.5-0.5B-Instruct` + LoRA | [`reply_finetuning.py`](scripts/reply_finetuning.py) |
| Reply checks | Regex rules and TF-IDF centroids | [`failure_checks.py`](scripts/failure_checks.py) |
| Routing | Three ordered rules | [`routing_and_eval.py`](scripts/routing_and_eval.py) |

---

## Dataset

The pipeline is powered by a single file, `banking.csv` (**25,545 rows, 25 columns**), which combines conversational support interactions with tabular credit data.

| Data slice | Size / coverage | Primary features | Target / function |
| :--- | :--- | :--- | :--- |
| Conversational support | 25,545 rows (100%) | `instruction`, `category`, `intent`, `response`, `tags` | Multi-class intent tagging & response generation |
| Credit risk | 935 rows (loan subset) | 19 tabular features | `cr_default` (0 = Repaid, 1 = Default) |

### Conversational support data

| Column | Type | Description |
| :--- | :--- | :--- |
| `instruction` | Text | Raw query submitted by the user |
| `category` | Categorical (9) | `CARD`, `LOAN`, `ACCOUNT`, `FIND`, `CONTACT`, `TRANSFER`, `ATM`, `PASSWORD`, `FEES` |
| `intent` | Categorical (26) | Fine-grained operational intent (see below) |
| `response` | Text | Domain-validated response template with placeholders such as `{{Credit Card}}`, `{{Company Website URL}}`, `{{Customer Support Phone Number}}` |
| `tags` | String markers | Linguistic variation / noise markers (see below) |

<details>
<summary><b>The 26 intent classes</b></summary>

`activate_card`, `activate_card_international_usage`, `apply_for_loan`, `apply_for_mortgage`, `block_card`, `cancel_card`, `cancel_loan`, `cancel_mortgage`, `cancel_transfer`, `check_card_annual_fee`, `check_current_balance_on_card`, `check_fees`, `check_loan_payments`, `check_mortgage_payments`, `check_recent_transactions`, `close_account`, `create_account`, `customer_service`, `dispute_ATM_withdrawal`, `find_ATM`, `find_branch`, `get_password`, `human_agent`, `make_transfer`, `recover_swallowed_card`, `set_up_password`

</details>

<details>
<summary><b>Linguistic variation tags</b></summary>

| Tag | Meaning | Tag | Meaning |
| :---: | :--- | :---: | :--- |
| B | Basic | P | Polite |
| I | Interrogative | Q | Colloquial |
| C | Coordinated | W | Offensive |
| N | Negation | K | Keywords-only |
| M | Morphological | E | Abbreviations |
| L | Semantic | Z | Typos |

</details>

### Credit risk data

Available only within the `apply_for_loan` intent (935 complete rows). Positive class rate for `cr_default` is approximately **19.4%**.

| Feature | Description | Example |
| :--- | :--- | :--- |
| `cr_loan_amnt` | Requested principal amount ($) | `$10,000.00` |
| `cr_term` | Loan tenure (months) | `36.0` |
| `cr_int_rate` | Assigned interest rate (%) | `14.65%` |
| `cr_installment` | Monthly installment ($) | `$348.40` |
| `cr_grade`, `cr_sub_grade` | Credit risk rating categories | `Grade 2`, `Sub-grade 14` |
| `cr_emp_length` | Employment duration (years) | `7.0` |
| `cr_home_ownership` | Housing status (encoded) | `5.0` |
| `cr_annual_inc` | Verified annual gross income ($) | `$48,000.00` |
| `cr_verification_status` | Income verification status (encoded) | `1.0` |
| `cr_purpose` | Loan purpose (encoded) | `2.0` |
| `cr_dti` | Debt-to-income ratio (%) | `28.46%` |
| `cr_delinq_2yrs` | Delinquencies in last 24 months | `0.0` |
| `cr_inq_last_6mths` | Credit inquiries in last 6 months | `3.0` |
| `cr_open_acc` | Open credit lines | `10.0` |
| `cr_pub_rec` | Derogatory public records | `0.0` |
| `cr_revol_bal` | Revolving credit balance ($) | `$5,374.00` |
| `cr_revol_util` | Revolving line utilization (%) | `59.4%` |
| `cr_total_acc` | Total credit accounts on file | `17.0` |
| **`cr_default`** | **Target** — 0 = Good, 1 = Default | `19.4%` positives |

---

## Pipeline Components

### Part A — Data Preparation & Splits

**Goal:** produce reliable train / validation / test splits and isolate the credit-risk subset.

- Load `banking.csv` and explore its structure.
- Stratified split into **train / val / test (72 / 8 / 20)** to preserve class balance.
- Filter the `apply_for_loan` rows with complete credit features into the credit-risk subset.

### Part B — Loan Risk Model

**Goal:** predict default likelihood from tabular features and turn it into an automated approve/deny decision.

- Handle class imbalance in `cr_default` via class weights or sampling adjustments.
- Train a **PyTorch MLP** (features are **scaled** before training), with early stopping on `credit_val`.
- Choose the **approve/deny threshold** that minimizes the expected cost on `credit_val`: approving a loan that defaults costs 5 times as much as rejecting a good customer.
- Evaluate on `credit_test` with Precision, Recall, F1-score, ROC-AUC and expected cost (not accuracy alone).
- Save the model, its scaler and the threshold; the router loads all three.

### Part C — Intent Classification (DistilBERT)

**Goal:** a lightweight transformer as the primary entry point for ticket routing.

- Fine-tune `distilbert-base-uncased` on the 26 intent classes.
- Evaluate with **Accuracy** and **Macro-F1** to ensure reliable triage across all intents.
- Check **accuracy by confidence bin** around the router's 0.40 threshold: the confidence is only useful if low-confidence predictions are the wrong ones.

### Part D — Customer Reply Generation (Qwen2.5 + LoRA)

**Goal:** generate support replies that follow structural and domain guidelines without leaking or inventing customer data.

**Placeholder strategy (information control & security):** the LLM never produces real customer data. It generates a *pre-response* containing raw placeholders (e.g. `{{Credit Card}}`), which the secure backend later hydrates from database records. This prevents hallucinated card numbers, account IDs, or contact details.

Placeholder filling itself (the backend hydration) is out of scope: the project evaluates the raw pre-response.

- Compare three systems on the same stratified sample of `test.csv` (2 queries per intent, 52 in total):
  - **Template baseline**: a fixed rule that answers with the first training reply of the same intent.
  - **Base `Qwen2.5-0.5B-Instruct`**, before adaptation.
  - **Qwen + LoRA**, fine-tuned with PEFT. The LoRA weights are produced in this part (`output/models/qwen_lora/`).
- Score every reply with the same functions (`reply_base_model.py`):
  - **TF-IDF similarity** to the closest reference of the same intent.
  - **Reply intent**: the intent whose TF-IDF centroid (mean of its training replies) is closest to the reply, compared with the intent the reply was asked to answer.
  - **Placeholder fidelity** against the reference: missing, extra, and invented (`[...]`, or `{{...}}` names that never appear in the training replies, which the backend can't fill).
- Run the **failure detectors** (`failure_checks.py`), one short function per failure: `[...]` placeholders, unknown `{{...}}` names, invented contacts (phones, URLs, emails), a change of alphabet, repetitions, and answers to the wrong intent. The worst examples of each are saved to `output/reports/failure_examples_<system>.json`: read them.

### Part E — End-to-End AI Routing

**Goal:** route each ticket to a specialized queue based on model outputs and business rules, implemented in `routing_and_eval.py`.

| Path | Queue | Trigger | Action |
| :---: | :--- | :--- | :--- |
| 1 | `customer_human_queue` | Explicit human request **or** intent confidence `< 0.40` | Manual review |
| 2 | `financial_queue` | Intent `apply_for_loan` | Run credit-risk pipeline and attach APPROVE / REJECT recommendation + score |
| 3 | `automated_it_queue` | Standard self-service ticket | Generate Qwen pre-response with placeholders; backend interpolates them from the secure database into the final reply |

---

## Evaluation Metrics

| Component | Metrics |
| :--- | :--- |
| Loan risk (MLP) | Precision, Recall, F1-score, ROC-AUC, expected cost |
| Intent classifier (DistilBERT) | Accuracy, Macro-F1 |
| Reply generator (template vs. base Qwen vs. LoRA) | TF-IDF similarity, reply intent accuracy, placeholder recall / missing / extra / invented, failure detector counts |
| Router | Path distribution on sample queries (queue correctness is checked by the router tests) |

---

## Results

Trained on a Colab T4 GPU. Every number is on test data the models never saw in training.

| Model | Metric | Value |
| :--- | :--- | :--- |
| PyTorch MLP (`credit_test`, 188 applicants) | ROC-AUC / F1 at threshold / expected cost per applicant | 0.899 / 0.595 / 0.346 (approving everyone: 1.064) |
| DistilBERT (`test.csv`, 5,109 messages) | Accuracy / Macro-F1 | 99.8% / 99.8% |

**Credit model.** It catches 36 of the 40 defaults, and the price is rejecting 45 applicants who would have repaid. The threshold (0.383) was chosen on only 76 validation rows, so it is a noisy estimate.

**Is the classifier's confidence meaningful?** Mostly yes: of the 5,100 predictions at 90% confidence or more, 99.9% are right, while of the 7 between 40% and 80% only one is. No test message fell below the 40% handoff threshold, so on this data the rule itself is untested.

### Reply generation: before and after LoRA

<p align="center">
  <img src="images/results.png" alt="Bar chart. Similarity to the real reply: template 0.71, base Qwen 0.41, Qwen with LoRA 0.71. Reply intent accuracy: 100%, 71%, 96%. Placeholder recall: 22%, 0%, 39%. Detector failures from base to LoRA: answers another intent 15 to 2, bracket placeholders 10 to 0, invented contacts 1 to 0, loops or alphabet switch 0 to 0." width="100%">
</p>

LoRA trained 1.08M of Qwen's 495M weights (0.22%) for 3 epochs on 18,392 replies: 3,450 steps, 85 minutes on a T4, training loss from 1.51 to 0.51. All three systems answered the same 52 stratified queries from `test.csv`:

| Metric | Template | Base Qwen | Qwen + LoRA |
| :--- | ---: | ---: | ---: |
| TF-IDF similarity (mean / median) | 0.715 / 0.731 | 0.408 / 0.407 | **0.710 / 0.696** |
| Reply intent accuracy | 100% | 71.2% | **96.2%** |
| Placeholder recall | 0.219 | 0.000 | **0.391** |
| Replies missing a reference placeholder | 24/52 | 29/52 | 19/52 |
| Replies with a placeholder the reference lacks | 28/52 | 0/52 | 36/52 |
| Replies with placeholders the backend can't fill | 0/52 | 10/52 | **0/52** |
| Replies answering another intent (detector) | 0/52 | 15/52 | **2/52** |

**How to read it.**
- **The base model knows English, not this bank.** It never writes a `{{placeholder}}` (recall 0), it writes 10 `[Your Bank Name]`-style brackets that would reach the customer as they are, and 15 of its replies drift to another topic.
- **LoRA learned the house style.** Its replies are as close to the real ones as copying a real reply (0.710 vs. 0.715), and it keeps more of the expected placeholders than the template does.
- **The template is a reference, not a rival.** It is given the correct intent and copies a real training reply, so its 100% is not a fair target. It also gives everyone with the same intent the same answer, which none of these metrics notice.
- **"Extra" placeholders are not errors.** LoRA adds placeholders the reference lacks in 36 replies, but all of them exist in the training replies, so the backend can fill them. In the dataset the same question gets replies with different placeholders.
- **The 2 remaining misses** are both `human_agent` replies that read like `customer_service` (margins 0.11 and 0.10): the two intents share most of their words.

### The full pipeline on unseen queries

[`evaluation/run.py`](evaluation/run.py) ran DistilBERT → router → MLP or Qwen + LoRA on the 52 evaluation queries, written for this project and absent from `banking.csv`, on a T4 GPU. Results are in [`evaluation/results.jsonl`](evaluation/results.jsonl).

| Criterion | Result | Minimum |
| :--- | ---: | ---: |
| Intent accuracy | 80.8% (42/52) | 75% |
| Intent macro-F1 | 79.7% | 70% |
| Intents recognized (at least one of two queries right) | 96.2% (25/26) | 85% |
| Routing accuracy | 96.2% (50/52) | 85% |
| Runs with a valid output and no error | 100% | 100% |
| Non-empty responses | 100% | 100% |
| Agent replies with no structural failure | 97.9% (47/48) | 90% |
| Agent replies that answer the intent Qwen was given | 85.4% (41/48) | 85% |
| Loan requests handled by the credit rules | 2/2 | 100% |

These are self-checked: the evaluation file has no answer key, so the expected intents were labelled by hand. The official grader may differ slightly.

**What it shows.**
- **New wording is harder than the test split.** Accuracy falls from 99.8% on `test.csv` to 80.8%, because `banking.csv` repeats a few phrasings per intent and the evaluation queries don't. `get_password` is the one intent never recognized: both "I forgot my password" queries became `set_up_password`.
- **One mistake is confident.** "Please transfer me to a human agent" was read as `make_transfer` with 95% confidence, so the customer got a bot reply. The 0.40 threshold can't catch an error the model is sure of.
- **The handoff rule worked once.** An inactive-card question scored 0.30 and went to a person instead of getting a wrong answer.
- **The loan rules hold.** $45,000 went to manual review for being above the $40,000 limit, and $12,000 was scored (0.34) and approved.
- **Qwen answers the query, not the label.** Six of the seven "wrong intent" replies come after DistilBERT picked the wrong intent, and Qwen replied to what the customer actually asked. The criterion counts that as a miss, which is why it sits just above its minimum.

---

## Evaluation

Your pipeline is graded on a set of new customer queries, two per intent, written for this evaluation (they are not rows of `banking.csv`). No LLM judge is used and nothing is retrained.

### What to run and submit

The last cell of the notebook runs the full pipeline on the evaluation queries:

```bash
python evaluation/run.py
```

- It needs the trained models in `output/models/` (DistilBERT, the Qwen LoRA and the credit MLP) and the base Qwen in the Hugging Face cache. It runs offline and stops if a model is missing, instead of falling back to defaults.
- It takes about 20 minutes on CPU (greedy decoding, up to 512 new tokens per reply).
- It saves `evaluation/results.jsonl` after every query and `evaluation/results.meta.json` with the hardware and model files. It won't overwrite an earlier run: pass `--output` with a new file name, or move the old one.

**Submit both files.** Each query is checked against its own ID and text, so results can't be edited or reassigned.

### The interface

`route(query)` in `routing_and_eval.py` receives **only the query** and returns a dict with:

| Key | Value |
| :--- | :--- |
| `intent` | One of the 26 intents |
| `confidence` | DistilBERT's probability for that intent, between 0 and 1 |
| `path` / `destination` | `human_handoff` / `customer_human_queue`, `credit_evaluation` / `financial_queue`, or `agent_reply` / `automated_it_queue` |
| `response` | The ticket text: the Qwen pre-response for `agent_reply`, the recommendation for `credit_evaluation` |
| `loan_amount` | Only for `credit_evaluation`: the amount extracted from the query |

### Approval criteria

Every criterion must reach its minimum.

| Criterion | Minimum |
| :--- | ---: |
| Intent accuracy | 75% |
| Intent macro-F1 | 70% |
| Intents recognized (at least one of its two queries right) | 85% |
| Routing accuracy | 85% |
| Runs with a valid output and no error | 100% |
| Non-empty responses | 100% |
| Agent replies with no structural failure | 90% |
| Agent replies that answer the intent Qwen was given | 85% |
| Loan requests handled by the credit rules | 100% |

- **Routing.** The expected path is human for `human_agent`, credit for `apply_for_loan` and the automated agent for every other intent. A low-confidence handoff to a human counts as a routing error.
- **Structural failures** are the ones the failure detectors find: `[...]` placeholders, `{{...}}` names that never appear in the training replies, invented contacts, a change of alphabet and repetitions. Which placeholders a reply uses is not graded: in the dataset, the same question has replies with different placeholders.
- **Reply intent** uses the intent centroids of Part D, compared with the intent the router gave Qwen. If DistilBERT is wrong, the intent criteria already count it; here only the reply is judged. A reply with no words in common with any centroid counts as a miss.
- **Loans.** The extracted amount must be right, and a loan above the automated limit (`MAX_LOAN_AMOUNT`, $40,000) must go to manual review.

### What is not measured

Whether a reply is correct, complete or follows the bank's policies, and the quality of the credit-risk decision for loans within the limit. Those need a rubric or a human reviewer.

---

## Getting Started

```bash
# 1. Create and activate an environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate the splits from data/banking.csv
#    (train/val/test.csv and credit_train/val/test.csv, all in data/)
python scripts/data_preparation.py

# 4. Run the notebook, part by part: it trains the models, compares them and routes sample queries
jupyter notebook main_notebook.ipynb

# 5. Run the tests (each part of the notebook also runs its own)
pytest
```

Training DistilBERT and the LoRA needs a GPU; the rest runs on CPU. Generating the Qwen replies on CPU takes about 20 seconds per query.

Core libraries: `pandas`, `scikit-learn`, `torch`, `transformers`, `datasets`, `peft`.

On Windows, set `PYTHONUTF8=1` before running the tests: some of them read UTF-8 files without saying so.

The trained weights are not in this repository because of their size. Run the notebook to produce them in `output/models/`.

---

## About

Built by [Jorge Duque](https://github.com/jorgeduque-cell) as a course sprint project. The brief, dataset, tests and code skeleton came from the course ([ASSIGNMENT.md](ASSIGNMENT.md)). The work here is the data preparation, the models, the failure detectors, the metrics and the router, developed with help from Claude Code.
