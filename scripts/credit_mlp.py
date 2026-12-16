"""
credit_mlp.py — PyTorch MLP Credit Risk Model

Trains an MLP that predicts the probability of default, picks the approval
threshold that minimizes the expected cost on the validation split, and saves
the model, its scaler and the threshold for the router.

Part B. You write `CreditMLP` (its `__init__` and `forward`), `train_mlp`,
`expected_cost` and `choose_threshold`.
Given as is: `prepare_data`, `build_mlp`, `predict_proba`, the evaluation helpers
and `save_credit_model` / `load_credit_model`, which the router uses in Part E.
"""

import json
import time

import joblib
import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from utils import CREDIT_FEATURES, CREDIT_TARGET, MODELS_DIR, RANDOM_SEED, setup_logging

log = setup_logging("credit_mlp")

# Approving a loan that defaults loses the principal; rejecting a good customer
# loses the interest. 5:1 is the usual ratio (German Credit cost matrix).
COST_APPROVE_DEFAULT = 5.0
COST_REJECT_GOOD = 1.0

MODEL_FILE = "credit_mlp.pt"
SCALER_FILE = "credit_mlp_scaler.joblib"
CONFIG_FILE = "credit_mlp.json"


#  Data preparation
def prepare_data(train_df, val_df, test_df):
    """Extract features/targets and scale them with a scaler fit on train only."""
    X_train = train_df[CREDIT_FEATURES].values
    y_train = train_df[CREDIT_TARGET].values.astype(int)
    X_val = val_df[CREDIT_FEATURES].values
    y_val = val_df[CREDIT_TARGET].values.astype(int)
    X_test = test_df[CREDIT_FEATURES].values
    y_test = test_df[CREDIT_TARGET].values.astype(int)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    log.info(
        f"Train: {len(y_train)} | Val: {len(y_val)} | Test: {len(y_test)} | "
        f"Default rate: {y_train.mean():.1%}"
    )
    return X_train_scaled, y_train, X_val_scaled, y_val, X_test_scaled, y_test, scaler


#  PyTorch MLP
class CreditMLP(nn.Module):
    """
    MLP for binary classification. Outputs logits; use predict_proba for probabilities.

    Architecture:
        Input → Linear(128) → ReLU → Dropout(0.3)
              → Linear(64)  → ReLU → Dropout(0.3)
              → Linear(1)
    """

    def __init__(self, input_dim):
        """
        Two hidden layers (128, 64) with ReLU and dropout, one logit out.

        Args:
        - input_dim: number of features per row (19 credit features).

        Steps:
        1. First, call super().__init__() and keep input_dim in self.input_dim:
           `save_credit_model` writes it to the config so the router can rebuild the model.
        2. Then, build self.net as an nn.Sequential with the layers of the class docstring.

        The last layer has no sigmoid. The model returns a logit, the loss
        (BCEWithLogitsLoss) applies the sigmoid itself, and `predict_proba` applies it
        when you need probabilities.

        Example:
        >>> m = CreditMLP(19)
        >>> m.input_dim
        19
        """
        # TODO (Part B): the layers of the MLP.
        # 1. super().__init__(); self.input_dim = input_dim
        # 2. self.net = nn.Sequential(Linear(input_dim, 128), ReLU, Dropout(0.3),
        #                             Linear(128, 64), ReLU, Dropout(0.3), Linear(64, 1))
        # Take into account that:
        #   - The attribute must be called self.net: the saved state_dict uses its keys,
        #     and load_credit_model rebuilds the model with build_mlp before loading them.
        #   - No Sigmoid at the end. With BCEWithLogitsLoss, a sigmoid in the model would
        #     be applied twice.
        super().__init__()
        self.input_dim = input_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        """
        Default logit for each row of x.

        Args:
        - x: float tensor of shape (batch, input_dim), already scaled.

        Returns:
        Tensor of shape (batch,): one logit per row, not (batch, 1).

        Example:
        >>> CreditMLP(19)(torch.zeros(5, 19)).shape
        torch.Size([5])
        """
        # TODO (Part B): run self.net and drop the last dimension.
        # Take into account that:
        #   - self.net returns (batch, 1). The loss compares against labels of shape
        #     (batch,), so squeeze the last dimension with .squeeze(-1). A plain
        #     .squeeze() would also drop the batch dimension of a batch of one.
        return self.net(x).squeeze(-1)


def build_mlp(input_dim):
    """Untrained credit MLP for input_dim features."""
    return CreditMLP(input_dim)


def predict_proba(model, X):
    """Probability of default for each row of the (already scaled) features."""
    model.eval()
    with torch.no_grad():
        logits = model(torch.as_tensor(X, dtype=torch.float32))
    return torch.sigmoid(logits).numpy()


def train_mlp(
    X_train, y_train, X_val, y_val, epochs=100, batch_size=32, patience=10, lr=1e-3
):
    """
    Train with Adam and a class-weighted BCE loss. Stops when the validation loss
    hasn't improved for `patience` epochs and restores the best weights.

    Args:
    - X_train, y_train: scaled features and 0/1 labels (1 = default) from `prepare_data`.
    - X_val, y_val: the validation split, used only to decide when to stop.
    - epochs: the most epochs to run.
    - batch_size: rows per gradient step.
    - patience: epochs without a better validation loss before stopping.
    - lr: Adam's learning rate.

    Returns:
    (model, train_time): the model with the weights of its best validation epoch, in
        eval mode, and the training time in seconds.

    Steps:
    1. First, seed torch with RANDOM_SEED and build the model with `build_mlp`.
    2. Then, the loss: BCEWithLogitsLoss with pos_weight = (number of 0s) / (number of 1s)
       in y_train, and an Adam optimizer.
    3. Then, convert the four arrays to float32 tensors.
    4. Then, for each epoch: shuffle the training rows, take a gradient step per batch,
       and compute the validation loss with the model in eval mode.
    5. Then, early stopping: when the validation loss improves, keep a copy of the
       weights and reset the counter; otherwise add one, and stop once it reaches patience.
    6. Finally, load the best weights, put the model in eval mode, log the epochs and
       the best validation loss, and return (model, train_time).

    About one applicant in five defaults. Without the class weight, predicting
    "repaid" for everyone already gives a low loss, and the model learns little about
    defaults. pos_weight makes each default count as much as all the good customers
    together.

    Example:
    >>> model, secs = train_mlp(X_train, y_train, X_val, y_val)
    >>> predict_proba(model, X_val).shape == (len(X_val),)
    True
    """
    # TODO (Part B): training loop with a class-weighted loss and early stopping.
    # 1. torch.manual_seed(RANDOM_SEED); model = build_mlp(X_train.shape[1])
    # 2. pos_weight = torch.tensor(n_neg / n_pos, dtype=torch.float32)
    #    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    #    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    # 3. Each epoch: model.train(); for idx in torch.randperm(n).split(batch_size):
    #    zero_grad, loss on (X[idx], y[idx]), backward, step.
    # 4. model.eval(); with torch.no_grad(): val_loss = loss_fn(model(X_v), y_v).item()
    # 5. Better val_loss: save {k: v.clone() for k, v in model.state_dict().items()}.
    #    Worse: bad_epochs += 1, and break when it reaches patience.
    # 6. model.load_state_dict(best_state); model.eval(); return model, elapsed seconds.
    # Take into account that:
    #   - Seed before building the model: the initial weights and the shuffling must be
    #     the same on every run (there is a test that trains twice and compares).
    #   - Clone the state_dict. Without .clone() the saved "best" tensors are the live
    #     weights, and they keep changing after the best epoch.
    #   - Labels go to BCEWithLogitsLoss as float32, not int.
    start = time.time()
    torch.manual_seed(RANDOM_SEED)
    model = build_mlp(X_train.shape[1])

    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    pos_weight = torch.tensor(n_neg / n_pos, dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    X_t = torch.as_tensor(X_train, dtype=torch.float32)
    y_t = torch.as_tensor(y_train, dtype=torch.float32)
    X_v = torch.as_tensor(X_val, dtype=torch.float32)
    y_v = torch.as_tensor(y_val, dtype=torch.float32)

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(X_t)).split(batch_size):
            optimizer.zero_grad()
            loss = loss_fn(model(X_t[idx]), y_t[idx])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_v), y_v).item()

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    train_time = time.time() - start
    log.info(
        f"Trained {epoch} epochs in {train_time:.1f}s | "
        f"best epoch {best_epoch}, val loss {best_loss:.4f}"
    )
    return model, train_time


#  Approval decision
def expected_cost(
    y_true,
    y_pred,
    cost_approve_default=COST_APPROVE_DEFAULT,
    cost_reject_good=COST_REJECT_GOOD,
):
    """
    Average cost per applicant. y_pred is 1 for reject (predicted default),
    0 for approve.

    Args:
    - y_true: 1 if the applicant defaulted, 0 if they repaid.
    - y_pred: 1 if the model rejects the applicant, 0 if it approves them.
    - cost_approve_default: cost of approving someone who defaults (a false negative).
    - cost_reject_good: cost of rejecting someone who would have repaid (a false positive).

    Returns:
    float: the total cost of the errors divided by the number of applicants.

    Steps:
    1. First, count the approved defaults (y_pred 0 and y_true 1) and the rejected
       good customers (y_pred 1 and y_true 0).
    2. Finally, weigh each count by its cost, add them and divide by len(y_true).

    Correct decisions cost nothing. This is the number `choose_threshold` minimizes,
    and the one Part B reports next to "approve everyone".

    Example:
    Two approved defaults at 5 and one rejected good customer at 1, over 4 applicants:

    >>> expected_cost([1, 1, 0, 0], [0, 0, 1, 0], 5.0, 1.0)
    2.75
    """
    # TODO (Part B): the average cost of the two kinds of error.
    # 1. approved_defaults = ((y_pred == 0) & (y_true == 1)).sum(); rejected_good likewise.
    # 2. return float((cost_approve_default * approved_defaults
    #                  + cost_reject_good * rejected_good) / len(y_true))
    # Take into account that:
    #   - Convert both inputs with np.asarray first: callers pass lists, Series and arrays.
    #   - y_pred 1 means *reject*. Mixing up which error is which gives the right cost
    #     only when the two costs are equal.
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    approved_defaults = ((y_pred == 0) & (y_true == 1)).sum()
    rejected_good = ((y_pred == 1) & (y_true == 0)).sum()
    total = cost_approve_default * approved_defaults + cost_reject_good * rejected_good
    return float(total / len(y_true))


def choose_threshold(
    y_true,
    y_proba,
    cost_approve_default=COST_APPROVE_DEFAULT,
    cost_reject_good=COST_REJECT_GOOD,
):
    """
    Threshold on the probability of default that minimizes the expected cost:
    reject when proba >= threshold. Tries every observed probability, plus 1.0
    (approve everyone).

    Args:
    - y_true: 0/1 labels of the validation split.
    - y_proba: the model's probability of default for the same rows.
    - cost_approve_default, cost_reject_good: the two error costs, as in `expected_cost`.

    Returns:
    float: the threshold t with the lowest expected cost on these rows, where an
        applicant is rejected when y_proba >= t.

    Steps:
    1. First, build the candidate thresholds: every distinct value in y_proba, plus 1.0.
    2. Then, for each candidate t, turn y_proba into decisions with (y_proba >= t) and
       compute their `expected_cost`.
    3. Finally, return the candidate with the lowest cost, as a float.

    Only the observed probabilities can change a decision, so trying each of them
    finds the true minimum, with no grid to tune. 1.0 is there for the case where
    approving everyone is cheapest. Choose the threshold on validation, never on
    test: test is for reporting how the chosen threshold does.

    Example:
    No defaults at all: rejecting anyone only costs money, so the threshold ends up
    above every probability and everyone is approved.

    >>> choose_threshold([0, 0, 0], [0.2, 0.5, 0.9])
    1.0
    """
    # TODO (Part B): try every useful threshold and keep the cheapest.
    # 1. candidates = np.unique(np.append(y_proba, 1.0))
    # 2. costs = [expected_cost(y_true, (y_proba >= t).astype(int), ...) for t in candidates]
    # 3. return float(candidates[int(np.argmin(costs))])
    # Take into account that:
    #   - Pass the two costs through to expected_cost: the tests call this with
    #     other ratios (1:1, 1:4, 10:1) and expect the optimum for those.
    #   - Without the extra 1.0, "approve everyone" is never tried, and with no
    #     defaults in y_true the best threshold would still reject someone.
    y_proba = np.asarray(y_proba)
    candidates = np.unique(np.append(y_proba, 1.0))
    costs = [
        expected_cost(
            y_true, (y_proba >= t).astype(int), cost_approve_default, cost_reject_good
        )
        for t in candidates
    ]
    return float(candidates[int(np.argmin(costs))])


#  Evaluation
def evaluate_at_threshold(y_true, y_proba, threshold=0.5):
    """Apply a decision threshold to probabilities and compute F1."""
    y_pred = (y_proba >= threshold).astype(int)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    return y_pred, f1


def evaluate_model(name, y_test, y_pred, y_proba):
    """Print evaluation metrics for a model."""
    auc = roc_auc_score(y_test, y_proba)
    ap = average_precision_score(y_test, y_proba)

    print(f"\n{'=' * 30}")
    print(f"  {name}: TEST RESULTS")
    print(classification_report(y_test, y_pred, target_names=["No Default", "Default"]))
    print(f"  AUC-ROC:       {auc:.4f}")
    print(f"  Avg Precision:  {ap:.4f}")

    return {"model": name, "auc_roc": float(auc), "avg_precision": float(ap)}


#  Persistence: what the router loads
def save_credit_model(model, scaler, threshold, model_dir=MODELS_DIR):
    """Save weights, scaler and threshold config to model_dir."""
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / MODEL_FILE)
    joblib.dump(scaler, model_dir / SCALER_FILE)
    config = {
        "input_dim": model.input_dim,
        "features": CREDIT_FEATURES,
        "threshold": float(threshold),
        "cost_approve_default": COST_APPROVE_DEFAULT,
        "cost_reject_good": COST_REJECT_GOOD,
    }
    with open(model_dir / CONFIG_FILE, "w") as f:
        json.dump(config, f, indent=2)
    log.info(f"Saved MLP, scaler and threshold ({threshold:.3f}) to {model_dir}")


def load_credit_model(model_dir=MODELS_DIR):
    """Return (model, scaler, threshold), or None if any of the three files is missing."""
    paths = [model_dir / MODEL_FILE, model_dir / SCALER_FILE, model_dir / CONFIG_FILE]
    if not all(p.exists() for p in paths):
        return None
    with open(model_dir / CONFIG_FILE) as f:
        config = json.load(f)
    model = build_mlp(config["input_dim"])
    model.load_state_dict(torch.load(model_dir / MODEL_FILE, weights_only=True))
    model.eval()
    scaler = joblib.load(model_dir / SCALER_FILE)
    return model, scaler, config["threshold"]
