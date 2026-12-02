"""Checks on the UCI modeling table. Skipped when it is not cached (building it downloads ~20 MB)."""
import pytest

from hospital_readmissions.data import GROUP, TARGET, patient_split
from hospital_readmissions.synpuf import cache_dir
from hospital_readmissions.uci import DEATH_OR_HOSPICE, UCI_FEATURES, load_uci


@pytest.fixture(scope="module")
def uci():
    if not (cache_dir() / "uci_readmit.parquet").exists():
        pytest.skip("uci_readmit.parquet not built; call hospital_readmissions.uci.load_uci() once")
    return load_uci()


def test_features_have_no_label_or_ids():
    assert not {TARGET, GROUP, "readmitted", "encounter_id", "patient_nbr"} & set(UCI_FEATURES)


def test_label_and_cohort(uci):
    assert set(uci[TARGET].unique()) <= {0, 1}
    assert (uci[TARGET] == uci["readmitted"].eq("<30")).all()
    assert uci["age"].between(18, 100).all()
    assert len(uci) == 98_490                      # 101,766 - 2,423 deaths/hospice - 853 under 18 / unknown sex
    assert uci[UCI_FEATURES].notna().all().all()


def test_patient_split_is_disjoint(uci):
    train, test = patient_split(uci)
    assert not set(train[GROUP]) & set(test[GROUP])
