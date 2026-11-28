from datetime import datetime, timedelta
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

def parse_dt(d, in_days=True):
    """
    Parse date
    """
    date = str(d)
    if date in ["None", "nan"]:
        return d
    fractional_day = 0
    if "/" in date:
        # Deal with inconsistent date format for HDHI dataset
        try:
            t = datetime.strptime(date, "%d/%m/%Y").timestamp()
        except:
            t = datetime.strptime(date, "%m/%d/%Y").timestamp()
        if not in_days:
            return t*86400
    else:
        if "." in date:
            fractional_day = date.split(".")[-1]
        t = (datetime.strptime(date.split(".")[0], "%Y%m%d") + timedelta(days=float(f"0.{fractional_day}"))).timestamp()
        if in_days:
            return t/86400
    return t

def load_synthetic_data(verbose: bool = False) -> pd.DataFrame:
    """
    Load and process data fom the Medicare Claims Synthetic Public Use Files (SynPUFs)
    Source: https://www.kaggle.com/datasets/anikannal/cms-synthetic-data
    """
    if verbose:
        print("Loading synthetic data...")

    synthetic_data = load_data(source=SYNTHETIC_SOURCE, path=SYNTHETIC_PATH)
    cleaned_synthetic_data = synthetic_data.sort_values(["DESYNPUF_ID", "CLM_ADMSN_DT"]).copy()
    cleaned_synthetic_data = cleaned_synthetic_data.reset_index()

    # Assume readmission as number of times a patient appears in the dataset
    stays_per_patient = cleaned_synthetic_data["DESYNPUF_ID"].value_counts()
    readmitted_patients = list(stays_per_patient[stays_per_patient > 1].index)

    if verbose:
        print(f"Number of readmitted patients: {len(readmitted_patients)}")
        print(f"Total number of patients: {len(stays_per_patient)}")
        print(f"Readmitted rate: {len(readmitted_patients) / len(stays_per_patient) * 100:.2f}%")

    # Calculate time between stays and categorize by 30-day cutoff
    days_until_next_admit = cleaned_synthetic_data.groupby("DESYNPUF_ID")["CLM_ADMSN_DT"].shift(-1).apply(parse_dt) - cleaned_synthetic_data.groupby("DESYNPUF_ID")["CLM_ADMSN_DT"].shift(0).apply(parse_dt)
    cleaned_synthetic_data["readmitted"] = [">30" if d > 30 else "<30" if d <= 30 else "No" for d in days_until_next_admit]
    if verbose:
        print(cleaned_synthetic_data["readmitted"].value_counts())
    
    return cleaned_synthetic_data

def load_uci_data(verbose: bool = False) -> pd.DataFrame:
    """
    Load and process data from the UC Irvine Diabetes 130 - US Hospitals for Years 1999-2008 dataset
    Source: https://archive.ics.uci.edu/dataset/296
    """
    if verbose:
        print("Loading UCI data...")

    uci_data = load_data(source=UCI_SOURCE, path=UCI_PATH)
    readmitted_patients = uci_data[uci_data["readmitted"] != "No"]
    stays_per_patient = uci_data["patient_nbr"].value_counts()
    if verbose:
        print(f"Number of readmitted patients: {len(readmitted_patients)}")
        print(f"Total number of patients: {len(stays_per_patient)}")
        print(f"Readmitted rate: {len(readmitted_patients) / len(stays_per_patient) * 100:.2f}%")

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
    cleaned_hdhi_data = hdhi_data.sort_values(["MRD No.", "D.O.A"]).copy()
    cleaned_hdhi_data = cleaned_hdhi_data.reset_index()

    # Assume readmission as number of times a patient appears in the dataset
    stays_per_patient = cleaned_hdhi_data["MRD No."].value_counts()
    readmitted_patients = list(stays_per_patient[stays_per_patient > 1].index)

    if verbose:
        print(f"Number of readmitted patients: {len(readmitted_patients)}")
        print(f"Total number of patients: {len(stays_per_patient)}")
        print(f"Readmitted rate: {len(readmitted_patients) / len(stays_per_patient) * 100:.2f}%")

    # Calculate time between stays and categorize by 30-day cutoff
    days_until_next_admit = cleaned_hdhi_data.groupby("MRD No.")["D.O.A"].shift(-1).apply(parse_dt) - cleaned_hdhi_data.groupby("MRD No.")["D.O.A"].shift(0).apply(parse_dt)
    cleaned_hdhi_data["readmitted"] = [">30" if d > 30 else "<30" if d <= 30 else "No" for d in days_until_next_admit]
    if verbose:
        print(cleaned_hdhi_data["readmitted"].value_counts())
    
    return cleaned_hdhi_data
