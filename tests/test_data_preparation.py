"""
test_data_preparation.py — Tests for data_preparation.py

Usage:
    pytest tests/test_data_preparation.py
"""

import pandas as pd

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


def test_sizes_add_up(banking_df, splits):
    train, val, test = splits
    total_rows = len(train) + len(val) + len(test)
    assert total_rows == len(banking_df), f"{total_rows} != {len(banking_df)}"


def test_no_leakage_between_splits(splits):
    train, val, test = splits
    assert not set(train.index) & set(test.index)
    assert not set(train.index) & set(val.index)
    assert not set(val.index) & set(test.index)


def test_proportions(banking_df, splits):
    train, val, test = splits
    train_pct = len(train) / len(banking_df)
    val_pct = len(val) / len(banking_df)
    test_pct = len(test) / len(banking_df)
    assert 0.65 < train_pct < 0.80, f"train={train_pct:.1%}"
    assert 0.05 < val_pct < 0.15, f"val={val_pct:.1%}"
    assert 0.15 < test_pct < 0.25, f"test={test_pct:.1%}"


def test_stratification_preserved(banking_df, splits):
    train, _, _ = splits
    full_dist = banking_df["intent"].value_counts(normalize=True)
    train_dist = train["intent"].value_counts(normalize=True)
    max_drift = max(
        abs(full_dist.get(i, 0) - train_dist.get(i, 0))
        for i in banking_df["intent"].unique()
    )
    assert max_drift < 0.02, f"max drift: {max_drift:.4f}"


def test_all_26_intents_in_train_and_test(splits):
    train, _, test = splits
    assert train["intent"].nunique() == 26, f"train={train['intent'].nunique()}"
    assert test["intent"].nunique() == 26, f"test={test['intent'].nunique()}"


def test_credit_subsets_non_empty(credit_data):
    for name, subset in zip(["train", "val", "test"], credit_data):
        assert len(subset) > 0, f"credit_{name} is empty"


def test_credit_subset_columns(credit_data):
    credit_train, _, _ = credit_data
    expected_cols = set(["instruction"] + CREDIT_FEATURES + [CREDIT_TARGET])
    cols = set(credit_train.columns)
    assert cols == expected_cols, (
        f"Extra: {cols - expected_cols}, Missing: {expected_cols - cols}"
    )


def test_no_nan_in_credit_features(credit_data):
    for name, subset in zip(["train", "val", "test"], credit_data):
        nan = subset[CREDIT_FEATURES + [CREDIT_TARGET]].isnull().sum().sum()
        assert nan == 0, f"NaN in credit_{name}={nan}"


def test_credit_subset_within_loan_rows(splits, credit_data):
    for name, split, subset in zip(["train", "val", "test"], splits, credit_data):
        loan_count = (split["intent"] == "apply_for_loan").sum()
        assert len(subset) <= loan_count, f"credit_{name}: {len(subset)} > {loan_count}"
        assert len(subset) < len(split)


def test_credit_subsets_come_from_their_split(splits, credit_data):
    """Each credit row keeps the index of its split, so no row leaks across splits."""
    for name, split, subset in zip(["train", "val", "test"], splits, credit_data):
        assert subset.index.isin(split.index).all(), (
            f"credit_{name} has rows from another split"
        )
    credit_train, credit_val, credit_test = credit_data
    assert not set(credit_train.index) & set(credit_val.index), (
        "Credit train/val overlap!"
    )
    assert not set(credit_train.index) & set(credit_test.index), (
        "Credit train/test overlap!"
    )
    assert not set(credit_val.index) & set(credit_test.index), (
        "Credit val/test overlap!"
    )


def test_write_splits_writes_every_csv(banking_df, tmp_path, monkeypatch):
    import data_preparation as dp

    paths = {}
    for const in [
        "TRAIN_CSV",
        "VAL_CSV",
        "TEST_CSV",
        "CREDIT_TRAIN_CSV",
        "CREDIT_VAL_CSV",
        "CREDIT_TEST_CSV",
    ]:
        paths[const] = tmp_path / getattr(dp, const).name
        monkeypatch.setattr(dp, const, paths[const])
    monkeypatch.setattr(dp, "DATA_DIR", tmp_path)

    written = dp.write_splits(banking_df)

    for path, split in zip(paths.values(), written):
        assert path.exists(), f"{path.name} not written"
        assert len(pd.read_csv(path)) == len(split), f"{path.name} row count"


def test_stratified_sample_covers_every_intent(splits):
    from data_preparation import stratified_sample

    _, _, test = splits
    sample = stratified_sample(test, n_per_intent=2)
    assert sample["intent"].nunique() == 26
    assert (sample["intent"].value_counts() == 2).all()
    assert len(sample) == 52


def test_stratified_sample_is_fixed(splits):
    from data_preparation import stratified_sample

    _, _, test = splits
    a, b = stratified_sample(test), stratified_sample(test)
    assert a["instruction"].tolist() == b["instruction"].tolist()
