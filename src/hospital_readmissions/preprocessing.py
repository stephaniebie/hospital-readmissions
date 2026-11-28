from datetime import datetime
from pathlib import Path

import kagglehub
import pandas as pd
from ucimlrepo import fetch_ucirepo

from hospital_readmissions.defaults import (
    HDHI_PATH,
    HDHI_SOURCE,
    SYNTHETIC_PATH,
    SYNTHETIC_SOURCE,
    UCI_PATH,
    UCI_SOURCE,
)


def load_data(source: str | int, path: str | list = None):
    """
    Load datasets from Kaggle or UCI source as Pandas DataFrames
    """
    # UCI
    if isinstance(source, int):
        data = fetch_ucirepo(id=source)
        if path:
            for p in path:
                data = data[p]
        return data

    # Kaggle
    directory = kagglehub.dataset_download(source)
    if path:
        return pd.read_csv(Path(directory) / path)
    return {
        fp.stem: pd.read_csv(fp, low_memory=False)
        for fp in Path(directory).glob("*")
    }

def _parse_cms_date(values: pd.Series) -> pd.Series:
    """
    Parse CMS claim dates stored as YYYYMMDD
    """
    values = values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    return pd.to_datetime(values, format="%Y%m%d", errors="coerce")


def _parse_hdhi_date(values: pd.Series) -> pd.Series:
    """
    Parse HDHI dates stored as either DD/MM/YYYY or MM/DD/YYYY
    """
    parsed = []
    for value in values:
        if pd.isna(value):
            parsed.append(pd.NaT)
            continue

        text = str(value).strip()
        try:
            parsed.append(datetime.strptime(text, "%d/%m/%Y"))
        except ValueError:
            try:
                parsed.append(datetime.strptime(text, "%m/%d/%Y"))
            except ValueError:
                parsed.append(pd.NaT)
    return pd.Series(parsed, index=values.index, dtype="datetime64[ns]")


def _add_readmission_outcome(
    df: pd.DataFrame,
    patient_col: str,
    admission_col: str,
    discharge_col: str,
    date_parser,
) -> pd.DataFrame:
    """
    Add readmission outcome to DataFrame

    A positive outcome is a subsequent admission from discharge through day 30.
    A negative outcome requires either a later admission beyond day 30 or a full
    30 days of observed follow-up after discharge. Otherwise the outcome is
    censored and ``readmitted_30d`` remains missing.
    """
    updated_df = df.copy()
    updated_df["admission_date"] = date_parser(updated_df[admission_col])
    updated_df["discharge_date"] = date_parser(updated_df[discharge_col])
    updated_df = updated_df.sort_values(
        [patient_col, "admission_date"], kind="stable", na_position="last"
    ).reset_index(drop=True)

    # Missing patient IDs must not be treated as one shared patient.
    next_admission = updated_df.groupby(patient_col)["admission_date"].shift(-1)
    gap_days = (next_admission - updated_df["discharge_date"]).dt.total_seconds() / 86400
    updated_df["days_to_next_admission"] = gap_days

    observation_end = updated_df["discharge_date"].max()
    complete_followup = updated_df["discharge_date"].notna() & (
        updated_df["discharge_date"] + pd.Timedelta(days=30) <= observation_end
    )
    valid_gap = gap_days.notna() & gap_days.ge(0)
    positive = valid_gap & gap_days.le(30)
    negative = (valid_gap & gap_days.gt(30)) | (gap_days.isna() & complete_followup)
    overlap = gap_days.lt(0)

    updated_df["readmitted_30d"] = pd.Series(pd.NA, index=updated_df.index, dtype="boolean")
    updated_df.loc[positive, "readmitted_30d"] = True
    updated_df.loc[negative, "readmitted_30d"] = False
    updated_df["readmitted"] = "Censored"
    updated_df.loc[negative & gap_days.isna(), "readmitted"] = "NO"
    updated_df.loc[valid_gap & gap_days.gt(30), "readmitted"] = ">30"
    updated_df.loc[positive, "readmitted"] = "<30"
    updated_df.loc[overlap, "readmitted"] = "Invalid/overlap"
    return updated_df

def load_synthetic_data(verbose: bool = False) -> pd.DataFrame:
    """
    Load and process data fom the Medicare Claims Synthetic Public Use Files (SynPUFs)
    Source: https://www.kaggle.com/datasets/anikannal/cms-synthetic-data
    """
    if verbose:
        print("Loading synthetic data...")

    synthetic_data = load_data(source=SYNTHETIC_SOURCE, path=SYNTHETIC_PATH)
    cleaned_synthetic_data = _add_readmission_outcome(
        synthetic_data,
        patient_col="DESYNPUF_ID",
        admission_col="CLM_ADMSN_DT",
        discharge_col="CLM_THRU_DT",
        date_parser=_parse_cms_date,
    )
    if verbose:
        eligible = cleaned_synthetic_data["readmitted_30d"].notna()
        readmitted_patients = cleaned_synthetic_data.loc[
            cleaned_synthetic_data["readmitted_30d"].eq(True), "DESYNPUF_ID"
        ].nunique()
        print(f"Patients with a 30-day readmission: {readmitted_patients}")
        print(f"Total patients: {cleaned_synthetic_data['DESYNPUF_ID'].nunique()}")
        print(f"Eligible encounters: {eligible.sum()} / {len(cleaned_synthetic_data)}")
        print(cleaned_synthetic_data["readmitted"].value_counts(dropna=False))
    
    return cleaned_synthetic_data

def load_uci_data(verbose: bool = False) -> pd.DataFrame:
    """
    Load and process data from the UC Irvine Diabetes 130 - US Hospitals for Years 1999-2008 dataset
    Source: https://archive.ics.uci.edu/dataset/296
    """
    if verbose:
        print("Loading UCI data...")

    uci_data = load_data(source=UCI_SOURCE, path=UCI_PATH)
    uci_data = uci_data.copy()
    labels = uci_data["readmitted"].astype("string").str.strip().str.upper()
    uci_data["readmitted_30d"] = pd.Series(pd.NA, index=uci_data.index, dtype="boolean")
    uci_data.loc[labels.eq("<30"), "readmitted_30d"] = True
    uci_data.loc[labels.isin([">30", "NO"]), "readmitted_30d"] = False
    stays_per_patient = uci_data["patient_nbr"].value_counts()
    if verbose:
        readmitted_patients = uci_data.loc[
            uci_data["readmitted_30d"].eq(True), "patient_nbr"
        ].nunique()
        print(f"Patients with a 30-day readmission: {readmitted_patients}")
        print(f"Total patients: {len(stays_per_patient)}")
        print(f"Eligible encounters: {uci_data['readmitted_30d'].notna().sum()} / {len(uci_data)}")
        print(uci_data["readmitted"].value_counts())
    return uci_data

def load_hdhi_data(verbose: bool = False) -> pd.DataFrame:
    """
    Load and process data from the Hero DMC Heart Institute Hospital Admission Dataset
    Source: https://www.kaggle.com/datasets/ashishsahani/hospital-admissions-data/data
    """
    if verbose:
        print("Loading HDHI data...")

    hdhi_data = load_data(source=HDHI_SOURCE, path=HDHI_PATH)
    cleaned_hdhi_data = _add_readmission_outcome(
        hdhi_data,
        patient_col="MRD No.",
        admission_col="D.O.A",
        discharge_col="D.O.D",
        date_parser=_parse_hdhi_date,
    )
    if verbose:
        eligible = cleaned_hdhi_data["readmitted_30d"].notna()
        readmitted_patients = cleaned_hdhi_data.loc[
            cleaned_hdhi_data["readmitted_30d"].eq(True), "MRD No."
        ].nunique()
        print(f"Patients with a 30-day readmission: {readmitted_patients}")
        print(f"Total patients: {cleaned_hdhi_data['MRD No.'].nunique()}")
        print(f"Eligible encounters: {eligible.sum()} / {len(cleaned_hdhi_data)}")
        print(cleaned_hdhi_data["readmitted"].value_counts(dropna=False))
    
    return cleaned_hdhi_data
