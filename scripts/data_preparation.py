"""
data_preparation.py — Data Exploration & Preparation

Loads banking.csv, prints an overview, creates stratified
train/val/test splits, and extracts the credit-risk subset.

Part A. You write `create_splits`, `extract_credit_subsets` and `stratified_sample`.
Given as is: `load_banking_csv`, `dataset_overview`, `verify_splits`, `write_splits`
and the `__main__` entry point. Every other part reads the CSVs written here, so
finish this part first.

Usage:
    python scripts/data_preparation.py   # writes the splits to data/
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from utils import (
    BANKING_CSV,
    CREDIT_FEATURES,
    CREDIT_TARGET,
    CREDIT_TEST_CSV,
    CREDIT_TRAIN_CSV,
    CREDIT_VAL_CSV,
    DATA_DIR,
    RANDOM_SEED,
    TEST_CSV,
    TRAIN_CSV,
    VAL_CSV,
    setup_logging,
)


def load_banking_csv() -> pd.DataFrame:
    """Read banking.csv and print its shape."""
    df = pd.read_csv(BANKING_CSV)
    print(f"Loaded banking.csv: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


log = setup_logging("data_prep")


# 1. Dataset overview
def dataset_overview(df: pd.DataFrame):
    """Print basic dataset statistics."""
    log.info(f"Shape: {df.shape}")
    log.info(f"Columns: {list(df.columns)}")

    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if len(missing) > 0:
        print("\nMissing values:")
        print(missing)
    else:
        print("\nNo missing values.")

    print(f"\nIntents: {df['intent'].nunique()}")
    print(f"Categories: {df['category'].nunique()}")
    print(f"\nIntent distribution:\n{df['intent'].value_counts()}")


# 2. Stratified splits
def create_splits(df: pd.DataFrame):
    """
    Create stratified train / val / test splits.

    Args:
    - df: the whole banking.csv, one row per customer query, with an "intent" column.

    Returns:
    (train, val, test): three DataFrames that together hold every row of df exactly
        once, about 72% / 8% / 20% of it, each keeping the original index labels.

    Steps:
    1. First, split df 80/20 into (train_full, test).
    2. Then, split train_full 90/10 into (train, val). 90% of 80% is the 72% overall.
    3. Finally, log the three sizes and return (train, val, test).

    Stratify both splits on the intent, so that each of the 26 intents keeps the same
    share in every split. Use RANDOM_SEED in both, so the splits are the same every
    time: the tests, the notebook and every later part rebuild them and must get the
    same rows.

    Example:
    >>> train, val, test = create_splits(df)                    # df has 25,545 rows
    >>> len(train) + len(val) + len(test) == len(df)
    True
    >>> round(len(test) / len(df), 2), round(len(val) / len(df), 2)
    (0.2, 0.08)
    """
    # TODO (Part A): two stratified splits with sklearn's train_test_split.
    # 1. train_test_split(df, test_size=0.20, stratify=df["intent"], random_state=RANDOM_SEED)
    # 2. The same on train_full with test_size=0.10, stratified on train_full["intent"].
    # 3. log.info the three sizes and return (train, val, test).
    # Take into account that:
    #   - The second split stratifies on train_full["intent"], not df["intent"]: the
    #     labels must line up with the rows being split.
    #   - Don't reset the index. Part A's checks (and the credit subsets) use the index
    #     labels to prove no row is in two splits.
    train_full, test = train_test_split(
        df, 
        test_size=0.20, stratify=df["intent"], 
        random_state=RANDOM_SEED
    )
    train, val = train_test_split(
        train_full,
        test_size=0.10,
        stratify=train_full["intent"],
        random_state=RANDOM_SEED,
    )
    log.info(f"Splits: train={len(train)}, val={len(val)}, test={len(test)}")
    return train, val, test


# 3. Credit subset extraction
def extract_credit_subsets(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """
    Extract credit-risk rows (intent == 'apply_for_loan') from
    the train, val and test splits.

    Args:
    - train, val, test: the three splits returned by `create_splits`.

    Returns:
    (credit_train, credit_val, credit_test): one DataFrame per split, with only the
        columns "instruction", the 19 CREDIT_FEATURES and CREDIT_TARGET, and only the
        loan rows whose features and target are all present.

    Steps:
    1. First, write a small helper that takes one split and keeps its rows with intent
       "apply_for_loan" and the columns ["instruction"] + CREDIT_FEATURES + [CREDIT_TARGET].
    2. Then, drop the rows that have a missing value in any feature or in the target.
    3. Finally, apply it to the three splits, log their sizes and the default rate of
       credit_train, and return the three.

    The credit subsets are taken *from each split*, not from banking.csv: a loan row in
    test must never end up in credit_train, or the MLP would be scored on rows it
    trained on.

    Example:
    >>> credit_train, credit_val, credit_test = extract_credit_subsets(train, val, test)
    >>> credit_train.index.isin(train.index).all()
    True
    >>> credit_train[CREDIT_FEATURES].isnull().sum().sum()
    0
    """
    # TODO (Part A): the loan rows of each split, with complete credit features.
    # 1. credit_cols = ["instruction"] + CREDIT_FEATURES + [CREDIT_TARGET]
    # 2. For each split: rows with split["intent"] == "apply_for_loan", only credit_cols,
    #    then .dropna(subset=CREDIT_FEATURES + [CREDIT_TARGET]).
    # 3. log.info the sizes and credit_train[CREDIT_TARGET].mean(), then return the three.
    # Take into account that:
    #   - Most rows of banking.csv have no credit data at all (the columns are NaN), and
    #     some loan rows are incomplete too. Only complete rows can train the MLP.
    #   - Keep the index: the tests check every credit row comes from its own split.
    credit_cols = ["instruction"] + CREDIT_FEATURES + [CREDIT_TARGET]

    def _credit_rows(split: pd.DataFrame) -> pd.DataFrame:
        loans = split.loc[split["intent"] == "apply_for_loan", credit_cols]
        return loans.dropna(subset=CREDIT_FEATURES + [CREDIT_TARGET])

    credit_train, credit_val, credit_test = (
        _credit_rows(split) for split in (train, val, test)
    )
    log.info(
        f"Credit subsets: train={len(credit_train)}, val={len(credit_val)}, "
        f"test={len(credit_test)}"
    )
    log.info(f"Default rate in credit_train: {credit_train[CREDIT_TARGET].mean():.3f}")
    return credit_train, credit_val, credit_test


# 4. Evaluation sample
def stratified_sample(df: pd.DataFrame, n_per_intent: int = 2, seed: int = RANDOM_SEED):
    """
    Fixed sample with n_per_intent rows of every intent, so every system is
    evaluated on the same queries and every intent is represented.

    Args:
    - df: a split with an "intent" column (Part D passes test.csv).
    - n_per_intent: how many rows to take from each intent.
    - seed: the random state, so two calls return the same rows.

    Returns:
    DataFrame: n_per_intent rows of each intent (52 rows for 26 intents and 2 per
        intent), sorted by intent, with a fresh 0..n-1 index.

    Steps:
    1. First, group df by intent and sample n_per_intent rows from each group with
       random_state=seed.
    2. Finally, sort by intent (a stable sort, so the order inside an intent is kept)
       and reset the index.

    Part D runs the template, the base Qwen and the LoRA on this sample. If the sample
    changed between calls, the three systems would be answering different queries and
    the comparison would mean nothing.

    Example:
    >>> s = stratified_sample(test, n_per_intent=2)
    >>> len(s), s["intent"].value_counts().unique().tolist()
    (52, [2])
    >>> s["instruction"].tolist() == stratified_sample(test)["instruction"].tolist()
    True
    """
    # TODO (Part A): n rows per intent, the same ones every call.
    # 1. df.groupby("intent", group_keys=False).sample(n=n_per_intent, random_state=seed)
    # 2. .sort_values(["intent"], kind="stable").reset_index(drop=True)
    # Take into account that:
    #   - Without random_state the sample changes on every call, and the template, base
    #     and LoRA rows of Part D would no longer be the same queries.
    sample = df.groupby("intent", group_keys=False).sample(
        n=n_per_intent, random_state=seed
    )
    return sample.sort_values(["intent"], kind="stable").reset_index(drop=True)


# 5. Verify splits
def verify_splits(train, val, test, df):
    """Verify no data leakage and sizes add up."""
    total = len(train) + len(val) + len(test)
    assert total == len(df), f"Sizes don't add up: {total} != {len(df)}"
    assert len(set(train.index) & set(val.index)) == 0, "Train/val overlap!"
    assert len(set(train.index) & set(test.index)) == 0, "Train/test overlap!"
    assert len(set(val.index) & set(test.index)) == 0, "Val/test overlap!"
    log.info("All split verifications passed ✓")


# 6. Write the splits
def write_splits(df: pd.DataFrame):
    """Create every split from banking.csv and write it to data/."""
    train, val, test = create_splits(df)
    verify_splits(train, val, test, df)
    credit_train, credit_val, credit_test = extract_credit_subsets(train, val, test)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        TRAIN_CSV: train,
        VAL_CSV: val,
        TEST_CSV: test,
        CREDIT_TRAIN_CSV: credit_train,
        CREDIT_VAL_CSV: credit_val,
        CREDIT_TEST_CSV: credit_test,
    }
    for path, split in outputs.items():
        split.to_csv(path, index=False)
        log.info(f"Wrote {path.relative_to(DATA_DIR.parent)} ({len(split)} rows)")
    return train, val, test, credit_train, credit_val, credit_test


if __name__ == "__main__":
    write_splits(load_banking_csv())
