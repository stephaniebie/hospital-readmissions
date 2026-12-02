"""Checks that protect the modeling results. Skipped when the cleaned tables are not built yet.

Run with:  pytest -q
"""
import numpy as np
import pytest

from hospital_readmissions.data import (ADMISSION_TIME, ATTRIBUTES, CHRONIC_FLAGS, GROUP, RECOMMENDED,
                                        RECOMMENDED_NO_FLAGS, TARGET, find_cleaned_dir, load_readmit, load_synpuf,
                                        load_table, patient_split)


def _built():
    try:
        find_cleaned_dir(build=False)
        return True
    except FileNotFoundError:
        return False


@pytest.fixture(scope="module")
def df():
    if not _built():
        pytest.skip("readmit_df.parquet not built; call hospital_readmissions.data.load_readmit() once")
    return load_readmit()


def test_feature_lists_have_no_leaky_columns():
    leaky = {"days_to_next_admission", "patient_id", "stay_id", "admission_date", "discharge_date",
             "observed_history_days", TARGET}
    for feats in (RECOMMENDED, RECOMMENDED_NO_FLAGS, ADMISSION_TIME):
        assert not leaky & set(feats)
    assert len(RECOMMENDED) == 27 and not set(CHRONIC_FLAGS) & set(RECOMMENDED_NO_FLAGS)
    use = {name for _, name, _, decision, _ in ATTRIBUTES if decision == "use"}
    assert set(RECOMMENDED) == use


def test_modeling_table_matches_checkpoint(df):
    assert df.shape == (63_874, 49)
    assert df[GROUP].nunique() == 37_658
    assert df[TARGET].mean() == pytest.approx(0.0955, abs=5e-4)
    # label is exactly days_to_next_admission <= 30
    expected = (df["days_to_next_admission"] <= 30).astype(int)
    assert np.array_equal(df[TARGET].to_numpy(), expected.to_numpy())


def test_patient_split_is_disjoint_and_stable(df):
    train, test = patient_split(df)
    assert not set(train[GROUP]) & set(test[GROUP])
    assert len(train) + len(test) == len(df)
    train2, _ = patient_split(df)
    assert train.index.equals(train2.index)


def test_prior_use_features_only_look_back(df):
    # recompute the outpatient counts for a sample of stays: only claims 1-365 days BEFORE admission count
    op = load_table("op_clean")
    sample = df.sample(300, random_state=0)
    op = op[op["DESYNPUF_ID"].isin(sample[GROUP])]
    for _, row in sample.iterrows():
        days_before = (row["admission_date"] - op.loc[op["DESYNPUF_ID"] == row[GROUP], "CLM_FROM_DT"]).dt.days
        assert row["prior_outpatient_visits_365d"] == days_before.between(1, 365).sum()
        assert row["prior_outpatient_visits_30d"] == days_before.between(1, 30).sum()


def test_synpuf_modeling_table_matches_clustering_cohort(df):
    # same age filter as preprocessing.clean_cms_synthetic: 63,874 - 166 stays aged over 100
    syn = load_synpuf()
    assert len(syn) == 63_708 and syn["age_at_admission"].between(18, 100).all()
