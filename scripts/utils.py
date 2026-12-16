"""Shared paths, constants and helpers (logging, seeding, reports)."""

import json
import logging
import random
from pathlib import Path

import numpy as np
import torch

RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "output"
MODELS_DIR = OUTPUTS_DIR / "models"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"
BANKING_CSV = DATA_DIR / "banking.csv"

CREDIT_TRAIN_CSV = DATA_DIR / "credit_train.csv"
CREDIT_VAL_CSV = DATA_DIR / "credit_val.csv"
CREDIT_TEST_CSV = DATA_DIR / "credit_test.csv"

TRAIN_CSV = DATA_DIR / "train.csv"
VAL_CSV = DATA_DIR / "val.csv"
TEST_CSV = DATA_DIR / "test.csv"

CREDIT_FEATURES = [
    "cr_loan_amnt",
    "cr_term",
    "cr_int_rate",
    "cr_installment",
    "cr_grade",
    "cr_sub_grade",
    "cr_emp_length",
    "cr_home_ownership",
    "cr_annual_inc",
    "cr_verification_status",
    "cr_purpose",
    "cr_dti",
    "cr_delinq_2yrs",
    "cr_inq_last_6mths",
    "cr_open_acc",
    "cr_pub_rec",
    "cr_revol_bal",
    "cr_revol_util",
    "cr_total_acc",
]
CREDIT_TARGET = "cr_default"


def setup_logging(name: str) -> logging.Logger:
    """Logger with a timestamped stream handler, added only once per name."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        h = logging.StreamHandler()
        h.setFormatter(
            logging.Formatter(
                "[%(asctime)s] %(name)s — %(message)s", datefmt="%H:%M:%S"
            )
        )
        logger.addHandler(h)
    return logger


def set_seed(seed: int = RANDOM_SEED):
    """Seed Python's and NumPy's random generators."""
    random.seed(seed)
    np.random.seed(seed)


def ensure_output_dirs():
    """Create the output, models, figures and reports directories."""
    for d in [OUTPUTS_DIR, MODELS_DIR, FIGURES_DIR, REPORTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def save_report(data, filename: str):
    """Write data as JSON to the reports directory."""
    ensure_output_dirs()
    path = REPORTS_DIR / filename
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"Report saved to {path}")


def check_gpu() -> bool:
    """Print whether a CUDA GPU is available and return it."""
    try:
        if torch.cuda.is_available():
            print(f"GPU available: {torch.cuda.get_device_name(0)}")
            return True
    except ImportError:
        pass
    print("No GPU available. Using CPU.")
    return False
