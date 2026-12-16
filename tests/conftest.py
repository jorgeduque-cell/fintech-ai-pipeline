"""
conftest.py — Shared fixtures for the SP2 tests

The splits are built in memory from banking.csv with the same functions and
seed as Part A of the notebook, so the tests don't depend on the generated CSVs.
"""

import pandas as pd
import pytest
from data_preparation import create_splits, extract_credit_subsets
from utils import BANKING_CSV


@pytest.fixture(scope="session")
def banking_df():
    """The full banking.csv as a DataFrame."""
    return pd.read_csv(BANKING_CSV)


@pytest.fixture(scope="session")
def splits(banking_df):
    """(train, val, test) as created in Part A."""
    return create_splits(banking_df)


@pytest.fixture(scope="session")
def credit_data(splits):
    """(credit_train, credit_val, credit_test) as created in Part A."""
    return extract_credit_subsets(*splits)


@pytest.fixture(scope="session")
def credit_mlp(credit_data):
    """(model, scaler, threshold) trained like Part B: early stopping and threshold on credit_val."""
    from credit_mlp import choose_threshold, predict_proba, prepare_data, train_mlp

    X_train, y_train, X_val, y_val, _, _, scaler = prepare_data(*credit_data)
    model, _ = train_mlp(X_train, y_train, X_val, y_val)
    return model, scaler, choose_threshold(y_val, predict_proba(model, X_val))
