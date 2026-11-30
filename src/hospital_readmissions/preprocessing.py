"""Load raw sources, attach readmission labels, and project onto a shared schema.

Teammate loaders (``load_synthetic_data`` / ``load_uci_data`` / ``load_hdhi_data``)
add ``readmitted`` (``<30`` / ``>30`` / ``NO`` / …) and ``readmitted_30d``.

Harmonizers (``clean_*`` / ``load_all_cleaned`` / ``load_harmonized_patient_sources``)
map each patient-level source onto shared conceptual columns for association and
clustering. Never concatenate sources for modeling — compare summaries only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo

from hospital_readmissions.data import (
    TARGET as SYN_TARGET,
    load_california_readmissions,
    load_cms_hrrp,
    load_cms_unplanned_hospital,
    load_readmit,
    load_uci_diabetes,
)
from hospital_readmissions.defaults import (
    HDHI_PATH,
    HDHI_SOURCE,
    SYNTHETIC_PATH,
    SYNTHETIC_SOURCE,
    UCI_PATH,
    UCI_SOURCE,
)

# ---------------------------------------------------------------------------
# Shared encounter schema (used by analysis.py / prototype.ipynb)
# ---------------------------------------------------------------------------

CANONICAL_COLS = [
    "source",
    "patient_id",
    "encounter_id",
    "age",
    "sex",
    "length_of_stay_days",
    "prior_inpatient_count",
    "prior_er_count",
    "prior_outpatient_count",
    "diagnosis_count",
    "heart_failure",
    "copd",
    "kidney",
    "diabetes",
    "readmitted_30d",
    "readmitted",
]

COMMON_MODEL_FEATURES = [
    "age",
    "sex",
    "length_of_stay_days",
    "prior_inpatient_count",
    "prior_er_count",
    "prior_outpatient_count",
    "diagnosis_count",
    "heart_failure",
    "copd",
    "kidney",
    "diabetes",
]

AGE_MAP_UCI = {f"[{a}-{a + 10})": a + 5 for a in range(0, 100, 10)}


@dataclass
class DatasetSpec:
    """Minimal per-source analysis configuration."""

    name: str
    target: str = "readmitted_30d"
    patient_id: str = "patient_id"
    features: list[str] = field(default_factory=lambda: list(COMMON_MODEL_FEATURES))
    grain: str = "encounter"  # encounter | facility | strata


# ---------------------------------------------------------------------------
# Raw loaders (refactor branch) — add readmitted / readmitted_30d
# ---------------------------------------------------------------------------

def load_data(source: str | int, path: str | list = None):
    """Load datasets from Kaggle or UCI source as Pandas DataFrames."""
    if isinstance(source, int):
        data = fetch_ucirepo(id=source)
        if path:
            for p in path:
                data = data[p]
        return data

    directory = kagglehub.dataset_download(source)
    if path:
        return pd.read_csv(Path(directory) / path)
    return {
        fp.stem: pd.read_csv(fp, low_memory=False)
        for fp in Path(directory).glob("*")
    }


def _parse_cms_date(values: pd.Series) -> pd.Series:
    """Parse CMS claim dates stored as YYYYMMDD."""
    values = values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    return pd.to_datetime(values, format="%Y%m%d", errors="coerce")


def _parse_hdhi_date(values: pd.Series) -> pd.Series:
    """Parse HDHI dates stored as either DD/MM/YYYY or MM/DD/YYYY."""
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
    """Add readmission outcome columns.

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
    """Load SynPUF inpatient claims and attach readmission labels.

    For modeling features (age, comorbidities, prior use), prefer
    ``clean_cms_synthetic()`` which uses the cleaned stay table.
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
    """Load UCI Diabetes 130-US Hospitals and attach a binary 30-day label."""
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
    """Load HDHI admissions and attach readmission labels from visit gaps."""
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


# ---------------------------------------------------------------------------
# Harmonizers — project onto shared conceptual columns
# ---------------------------------------------------------------------------

def _has_icd(cols: list[pd.Series], prefixes: list[str]) -> pd.Series:
    mask = pd.Series(False, index=cols[0].index)
    for s in cols:
        s = s.astype(str)
        m = pd.Series(False, index=s.index)
        for p in prefixes:
            m = m | s.str.startswith(p)
        mask = mask | m
    return mask.astype(int)


def _readmitted_from_gap(days: pd.Series, readmit_30: pd.Series) -> pd.Series:
    """Build ``<30`` / ``>30`` / ``NO`` labels from gap days + binary flag."""
    out = pd.Series("NO", index=days.index, dtype="object")
    positive = readmit_30.eq(1) | readmit_30.eq(True)
    out.loc[positive] = "<30"
    later = days.gt(30)
    out.loc[later & ~positive] = ">30"
    return out


def clean_cms_synthetic(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Project the cleaned SynPUF stay table onto the shared encounter schema."""
    raw = load_readmit(renamed=True) if df is None else df.copy()
    sex = (
        raw["sex"]
        .astype(str)
        .str.upper()
        .map({"M": "Male", "F": "Female", "1": "Male", "2": "Female"})
    )
    days = pd.to_numeric(raw.get("days_to_next_admission"), errors="coerce")
    y = raw[SYN_TARGET]
    out = pd.DataFrame(
        {
            "source": "cms_synthetic",
            "patient_id": raw["patient_id"].astype(str),
            "encounter_id": raw["stay_id"].astype(str)
            if "stay_id" in raw.columns
            else pd.RangeIndex(len(raw)).astype(str),
            "age": pd.to_numeric(raw["age_at_admission"], errors="coerce"),
            "sex": sex,
            "length_of_stay_days": pd.to_numeric(
                raw["length_of_stay_days"], errors="coerce"
            ).clip(upper=14),
            "prior_inpatient_count": pd.to_numeric(
                raw["prior_inpatient_stays_365d"], errors="coerce"
            )
            .fillna(0)
            .clip(upper=10),
            "prior_er_count": pd.to_numeric(
                raw["prior_er_visits_365d"], errors="coerce"
            )
            .fillna(0)
            .clip(upper=10),
            "prior_outpatient_count": pd.to_numeric(
                raw["prior_outpatient_visits_365d"], errors="coerce"
            )
            .fillna(0)
            .clip(upper=20),
            "diagnosis_count": pd.to_numeric(
                raw["diagnosis_count"], errors="coerce"
            ).clip(upper=16),
            "heart_failure": raw["heart_failure"].fillna(0).astype(int),
            "copd": raw["copd"].fillna(0).astype(int),
            "kidney": raw["chronic_kidney_disease"].fillna(0).astype(int),
            "diabetes": raw["diabetes"].fillna(0).astype(int),
            "readmitted_30d": y.astype(int),
            "readmitted": _readmitted_from_gap(days, y),
        }
    )
    return out.loc[out["age"].between(18, 100)].reset_index(drop=True)


def clean_uci_encounters(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build the UCI 30-day label and shared columns (no pooling with SynPUF)."""
    if df is None:
        try:
            raw = load_uci_data()
        except Exception:
            raw = load_uci_diabetes()
    else:
        raw = df.copy()

    if "readmitted" not in raw.columns:
        raise KeyError("UCI file missing readmitted column")

    for col in ("diag_1", "diag_2", "diag_3"):
        if col not in raw.columns:
            raw[col] = pd.NA

    heart = _has_icd([raw["diag_1"], raw["diag_2"], raw["diag_3"]], ["428"])
    copd = _has_icd(
        [raw["diag_1"], raw["diag_2"], raw["diag_3"]],
        ["490", "491", "492", "493", "494", "495", "496"],
    )
    kidney = _has_icd([raw["diag_1"], raw["diag_2"], raw["diag_3"]], ["585", "586"])

    labels = raw["readmitted"].astype("string").str.strip()
    if "readmitted_30d" in raw.columns and raw["readmitted_30d"].notna().any():
        y = raw["readmitted_30d"].fillna(False).astype(int)
    else:
        y = labels.eq("<30").astype(int)

    out = pd.DataFrame(
        {
            "source": "uci_diabetes",
            "patient_id": raw["patient_nbr"].astype(str),
            "encounter_id": raw["encounter_id"].astype(str),
            "age": raw["age"].map(AGE_MAP_UCI).astype(float),
            "sex": raw["gender"].map({"Female": "Female", "Male": "Male"}),
            "length_of_stay_days": pd.to_numeric(
                raw["time_in_hospital"], errors="coerce"
            ).clip(upper=14),
            "prior_inpatient_count": pd.to_numeric(
                raw["number_inpatient"], errors="coerce"
            )
            .fillna(0)
            .clip(upper=10),
            "prior_er_count": pd.to_numeric(
                raw["number_emergency"], errors="coerce"
            )
            .fillna(0)
            .clip(upper=10),
            "prior_outpatient_count": pd.to_numeric(
                raw["number_outpatient"], errors="coerce"
            )
            .fillna(0)
            .clip(upper=20),
            "diagnosis_count": pd.to_numeric(
                raw["number_diagnoses"], errors="coerce"
            ).clip(upper=16),
            "heart_failure": heart,
            "copd": copd,
            "kidney": kidney,
            "diabetes": 1,
            "readmitted_30d": y,
            "readmitted": labels,
        }
    )
    keep = out["age"].between(18, 100) & out["sex"].isin(["Male", "Female"])
    return out.loc[keep].reset_index(drop=True)


def clean_hdhi_encounters(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Project HDHI admissions onto the shared schema (overlapping features only).

    HDHI has no COPD flag and no prior utilization counts; those columns are
    omitted so association/cluster helpers treat them as unavailable.
    """
    raw = load_hdhi_data() if df is None else df.copy()
    if "readmitted_30d" not in raw.columns:
        raise KeyError("HDHI frame missing readmitted_30d; run load_hdhi_data first")

    sex = (
        raw["GENDER"]
        .astype(str)
        .str.strip()
        .str.upper()
        .map({"M": "Male", "F": "Female", "MALE": "Male", "FEMALE": "Female"})
    )
    eligible = raw["readmitted_30d"].notna()
    raw = raw.loc[eligible].copy()
    sex = sex.loc[eligible]

    out = pd.DataFrame(
        {
            "source": "hdhi",
            "patient_id": raw["MRD No."].astype(str),
            "encounter_id": raw["SNO"].astype(str)
            if "SNO" in raw.columns
            else pd.RangeIndex(len(raw)).astype(str),
            "age": pd.to_numeric(raw["AGE"], errors="coerce"),
            "sex": sex,
            "length_of_stay_days": pd.to_numeric(
                raw["DURATION OF STAY"], errors="coerce"
            ).clip(upper=30),
            "heart_failure": pd.to_numeric(raw["HEART FAILURE"], errors="coerce")
            .fillna(0)
            .astype(int),
            "kidney": pd.to_numeric(raw["CKD"], errors="coerce").fillna(0).astype(int),
            "diabetes": pd.to_numeric(raw["DM"], errors="coerce").fillna(0).astype(int),
            "readmitted_30d": raw["readmitted_30d"].astype(int),
            "readmitted": raw["readmitted"].astype(str),
        }
    )
    keep = out["age"].between(18, 100) & out["sex"].isin(["Male", "Female"])
    return out.loc[keep].reset_index(drop=True)


def clean_cms_hospital_scores(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Facility-level 30-day unplanned/readmission scores from CMS PDC."""
    raw = load_cms_unplanned_hospital() if df is None else df.copy()
    measure = raw["Measure ID"].astype(str)
    keep = measure.str.startswith(("READM_30", "READM-30", "Hybrid_HWR"), na=False)
    out = raw.loc[keep].copy()
    out["score"] = pd.to_numeric(
        out["Score"].replace(
            {
                "Not Available": np.nan,
                "Not Applicable": np.nan,
                "Too Few to Report": np.nan,
                "": np.nan,
                "N/A": np.nan,
            }
        ),
        errors="coerce",
    )
    out["source"] = "cms_unplanned_hospital"
    return out.reset_index(drop=True)


def clean_cms_hrrp(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """HRRP facility × condition with excess readmission ratios."""
    raw = load_cms_hrrp() if df is None else df.copy()
    out = raw.copy()
    for col in (
        "Excess Readmission Ratio",
        "Predicted Readmission Rate",
        "Expected Readmission Rate",
        "Number of Discharges",
        "Number of Readmissions",
    ):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out["source"] = "cms_hrrp"
    return out.reset_index(drop=True)


def _ca_rate(row: pd.Series) -> float:
    for key in (
        "30-day Readmission Rate (ICD-10)",
        "30-day Readmission Rate (ICD-9)",
    ):
        raw = str(row.get(key, "") or "").replace("%", "").strip()
        if not raw or raw.lower() == "nan":
            continue
        try:
            return float(raw)
        except ValueError:
            continue
    return np.nan


def clean_california_strata(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Statewide (County == State) strata with a numeric rate_pct column."""
    raw = load_california_readmissions() if df is None else df.copy()
    out = raw.copy()
    out.columns = [c.strip() for c in out.columns]
    out["rate_pct"] = out.apply(_ca_rate, axis=1)
    out["source"] = "california_hcai"
    state = out["County"].astype(str).str.strip().eq("State")
    return out.loc[state].reset_index(drop=True)


def target_definition_table() -> pd.DataFrame:
    """Document how each source defines (or cannot define) a 30-day outcome."""
    return pd.DataFrame(
        [
            {
                "source": "cms_synthetic",
                "grain": "patient stay",
                "label": "next inpatient admission ≤ 30 days after discharge",
                "censoring": "exclude late-window discharges and deaths (done upstream)",
                "notes": "Synthetic Medicare; weak real-world inferential value",
            },
            {
                "source": "uci_diabetes",
                "grain": "hospital encounter (diabetes cohort)",
                "label": "readmitted == '<30'",
                "censoring": "label provided by source; >30 and NO both count as 0",
                "notes": "Real US hospitals 1999–2008; diabetes-only population",
            },
            {
                "source": "hdhi",
                "grain": "hospital admission (cardiology-focused)",
                "label": "next admission ≤ 30 days after discharge",
                "censoring": "drop Invalid/overlap and incomplete 30-day follow-up",
                "notes": "No COPD / prior-utilization fields; associations limited to available features",
            },
            {
                "source": "cms_unplanned_hospital",
                "grain": "facility × measure",
                "label": "CMS 30-day unplanned / hybrid hospital-wide rates",
                "censoring": "facility scores with Not Available dropped",
                "notes": "Aggregate only; no patient features",
            },
            {
                "source": "cms_hrrp",
                "grain": "facility × condition",
                "label": "excess readmission ratio (not a raw probability)",
                "censoring": "program reporting rules",
                "notes": "Compare program pressure, not patient-level associations",
            },
            {
                "source": "california_hcai",
                "grain": "strata × year",
                "label": "all-cause unplanned 30-day rate",
                "censoring": "statewide strata rows only",
                "notes": "Age/sex/race/payer strata for direction checks vs SynPUF",
            },
        ]
    )


def load_harmonized_patient_sources(
    *,
    include_hdhi: bool = True,
    verbose: bool = False,
) -> dict[str, pd.DataFrame]:
    """Harmonize the three patient-level sources used for clustering / association.

    Uses the cleaned SynPUF stay table for rich CMS features, the UCI loader
    (with ``readmitted`` labels), and optionally HDHI.
    """
    if verbose:
        print("Harmonizing cms_synthetic from cleaned stay table...")
    out: dict[str, pd.DataFrame] = {"cms_synthetic": clean_cms_synthetic()}

    if verbose:
        print("Harmonizing uci_diabetes...")
    try:
        uci_raw = load_uci_data(verbose=verbose)
        out["uci_diabetes"] = clean_uci_encounters(uci_raw)
    except Exception:
        out["uci_diabetes"] = clean_uci_encounters()

    if include_hdhi:
        if verbose:
            print("Harmonizing hdhi...")
        try:
            hdhi_raw = load_hdhi_data(verbose=verbose)
            out["hdhi"] = clean_hdhi_encounters(hdhi_raw)
        except Exception as exc:
            if verbose:
                print(f"Skipping HDHI ({exc})")
    return out


def load_all_cleaned(*, include_hdhi: bool = True) -> dict[str, pd.DataFrame]:
    """Clean every available source independently. Never concatenates for modeling."""
    patient = load_harmonized_patient_sources(include_hdhi=include_hdhi)
    return {
        **patient,
        "cms_unplanned_hospital": clean_cms_hospital_scores(),
        "cms_hrrp": clean_cms_hrrp(),
        "california_hcai": clean_california_strata(),
    }
