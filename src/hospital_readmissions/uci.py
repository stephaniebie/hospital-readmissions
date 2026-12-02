"""UCI Diabetes 130-US Hospitals (1999-2008): the modeling table, with the dataset's own features.

Used by ``notebooks/model_tuning_uci.ipynb``. The SynPUF models use SynPUF's 27 features
(``data.RECOMMENDED``); here the UCI models use what UCI records about each encounter, so each
dataset is modeled on its own terms and only the results are compared (never pooled rows).

    from hospital_readmissions.uci import load_uci, UCI_FEATURES
    from hospital_readmissions.data import patient_split, TARGET, GROUP

    df = load_uci()                          # ~97k encounters, one row per encounter
    train, test = patient_split(df)          # whole patients in train or test

The target and patient-id columns use the SynPUF names (``data.TARGET`` = ``readmitted_30_days``,
``data.GROUP`` = ``patient_id``) so the helpers in ``modeling.py`` work on both tables unchanged.

Decisions (each row of ``UCI_ATTRIBUTES`` gives the reason for one column):

* **Label.** ``readmitted == "<30"`` is 1; ``">30"`` and ``"NO"`` are 0. The dataset ships this label;
  we cannot recompute it from dates. The raw 3-level label is kept in ``readmitted`` for the
  "<30 vs. NO only" sensitivity check.
* **Deaths and hospice are dropped** (discharge disposition 11, 13, 14, 19, 20, 21; about 2.4% of
  encounters). These patients cannot be readmitted, so their "not readmitted" labels say nothing
  about risk. The SynPUF cleaning excluded stays where the patient died for the same reason.
* **Same cohort filter as the clustering notebook** (``preprocessing.clean_uci_encounters``):
  ages 18-100 (age-band midpoints) and sex recorded as Male or Female.
* **Several encounters per patient are kept**; the patient-level split and grouped CV keep each
  patient on one side, the same rule as SynPUF.
* **High-cardinality codes are grouped** (ICD-9 diagnoses into the 9 groups of Strack et al. 2014;
  admission / discharge ids into a handful of readable groups; medical specialty into its 10 most
  common values). The SynPUF feature selection found raw codes get memorised.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hospital_readmissions.data import GROUP, TARGET, find_real_world_dir

# --------------------------------------------------------------------------- grouping maps

# discharge_disposition_id values meaning the patient died or went to hospice (IDS_mapping.csv)
DEATH_OR_HOSPICE = {11, 13, 14, 19, 20, 21}

ADMISSION_TYPE = {1: "emergency", 7: "emergency", 2: "urgent", 3: "elective", 4: "other",
                  5: "unknown", 6: "unknown", 8: "unknown"}
ADMISSION_SOURCE = {1: "referral", 2: "referral", 3: "referral", 7: "emergency_room",
                    4: "transfer", 5: "transfer", 6: "transfer", 10: "transfer", 22: "transfer", 25: "transfer",
                    9: "unknown", 15: "unknown", 17: "unknown", 20: "unknown", 21: "unknown"}
DISCHARGE_DISPOSITION = {1: "home", 6: "home_health", 8: "home_health",
                         3: "nursing_facility", 4: "nursing_facility", 24: "nursing_facility",
                         2: "other_inpatient_or_rehab", 5: "other_inpatient_or_rehab", 9: "other_inpatient_or_rehab",
                         15: "other_inpatient_or_rehab", 22: "other_inpatient_or_rehab",
                         23: "other_inpatient_or_rehab", 27: "other_inpatient_or_rehab",
                         28: "other_inpatient_or_rehab", 29: "other_inpatient_or_rehab",
                         30: "other_inpatient_or_rehab",
                         7: "left_against_advice", 18: "unknown", 25: "unknown", 26: "unknown"}
AGE_MIDPOINT = {f"[{a}-{a + 10})": a + 5 for a in range(0, 100, 10)}

ALL_MEDS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide",
            "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose", "miglitol",
            "troglitazone", "tolazamide", "examide", "citoglipton", "insulin", "glyburide-metformin",
            "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"]
# Medications prescribed on at least 1% of encounters; the other 15 are almost always "No".
COMMON_MEDS = ["metformin", "repaglinide", "glimepiride", "glipizide", "glyburide", "pioglitazone",
               "rosiglitazone", "insulin"]

# --------------------------------------------------------------------------- feature list

# (column, meaning, decision, why)
UCI_ATTRIBUTES = [
    ("age", "Age-band midpoint in years (the file gives 10-year bands).", "use", "Standard demographic; numeric so a tree can split on bands."),
    ("sex", "Male or Female.", "use", "Standard demographic."),
    ("race", "Caucasian, AfricanAmerican, Hispanic, Asian, Other, or Unknown (2% missing).", "use", "Standard demographic; missing kept as its own group."),
    ("payer", "Payer code (MC = Medicare, ...), Unknown when missing (40%).", "use", "Insurance type; missingness itself is common enough to be a group."),
    ("medical_specialty", "Admitting physician's specialty: 10 most common, Other, or Unknown (49% missing).", "use", "73 raw values; grouped so the tree cannot memorise rare ones."),
    ("admission_type", "Emergency, urgent, elective, other, unknown.", "use", "Grouped from admission_type_id."),
    ("admission_source", "Emergency room, referral, transfer, other, unknown.", "use", "Grouped from admission_source_id."),
    ("discharge_disposition", "Home, home health, nursing facility, other inpatient / rehab, left against advice, unknown.", "use", "Grouped from discharge_disposition_id; known at discharge, the usual time to score risk."),
    ("time_in_hospital", "Length of stay in days (1-14).", "use", "Same idea as SynPUF length_of_stay_days."),
    ("num_lab_procedures", "Lab tests during the encounter.", "use", "Intensity of the stay."),
    ("num_procedures", "Non-lab procedures during the encounter.", "use", "Intensity of the stay."),
    ("num_medications", "Distinct medications given during the encounter.", "use", "Intensity of the stay."),
    ("number_outpatient", "Outpatient visits in the year before the encounter.", "use", "Prior utilisation (SynPUF: prior_outpatient_visits_365d)."),
    ("number_emergency", "Emergency visits in the year before the encounter.", "use", "Prior utilisation (SynPUF: prior_er_visits_365d)."),
    ("number_inpatient", "Inpatient visits in the year before the encounter.", "use", "Prior utilisation (SynPUF: prior_inpatient_stays_365d)."),
    ("number_diagnoses", "Diagnoses entered for the encounter.", "use", "SynPUF: diagnosis_count."),
    ("diag_1_group", "Primary diagnosis grouped into 9 ICD-9 chapters (Strack et al. 2014).", "use", "~700 raw codes; grouped for the same reason SynPUF dropped raw diagnosis codes."),
    ("diag_2_group", "Secondary diagnosis, same grouping.", "use", "As above."),
    ("diag_3_group", "Additional secondary diagnosis, same grouping.", "use", "As above."),
    ("heart_failure", "1 if any of the 3 diagnoses is ICD-9 428 (heart failure).", "use", "Same definition as the clustering notebook; comparable with SynPUF's flag."),
    ("copd", "1 if any of the 3 diagnoses is ICD-9 490-496.", "use", "As above."),
    ("kidney", "1 if any of the 3 diagnoses is ICD-9 585-586 (chronic kidney disease / renal failure).", "use", "As above."),
    ("max_glu_serum", "Glucose serum test result, or 'not_measured' (95%).", "use", "Whether and how glucose was tested."),
    ("A1Cresult", "HbA1c test result, or 'not_measured' (83%).", "use", "Strack et al. found HbA1c testing associated with readmission."),
    *[(m, f"{m}: No / Steady / Up / Down.", "use", "Prescribed on at least 1% of encounters.") for m in COMMON_MEDS],
    ("n_diabetes_meds", "How many of the 23 diabetes medications were prescribed.", "use", "Summarises the 15 rare medication columns that are dropped individually."),
    ("n_med_changes", "How many diabetes medications were dosed up or down.", "use", "Summarises medication changes during the stay."),
    ("change", "Any diabetes medication changed (Ch / No).", "use", "Shipped with the dataset."),
    ("diabetesMed", "Any diabetes medication prescribed (Yes / No).", "use", "Shipped with the dataset."),
    ("weight", "Weight band.", "drop", "97% missing."),
    ("encounter_id", "Encounter id.", "drop", "Identifier."),
    ("patient_nbr", "Patient id.", "split only", "Renamed to patient_id; keeps each patient on one side of the split."),
]
UCI_FEATURES = [c for c, _, decision, _ in UCI_ATTRIBUTES if decision == "use"]

# --------------------------------------------------------------------------- building the table


def _diag_group(code: pd.Series) -> pd.Series:
    """ICD-9 chapter groups used by Strack et al. (2014), the paper that released the dataset."""
    s = code.astype("string")
    num = pd.to_numeric(s.where(~s.str.match(r"^[VE]", na=False)), errors="coerce")
    out = pd.Series("other", index=code.index, dtype=object)
    rules = [
        ("circulatory", num.between(390, 459.99) | (num.floordiv(1) == 785)),
        ("respiratory", num.between(460, 519.99) | (num.floordiv(1) == 786)),
        ("digestive", num.between(520, 579.99) | (num.floordiv(1) == 787)),
        ("diabetes", num.floordiv(1) == 250),
        ("injury", num.between(800, 999.99)),
        ("musculoskeletal", num.between(710, 739.99)),
        ("genitourinary", num.between(580, 629.99) | (num.floordiv(1) == 788)),
        ("neoplasms", num.between(140, 239.99)),
    ]
    for name, mask in rules:
        out[mask.fillna(False).to_numpy()] = name
    out[s.isna().to_numpy()] = "missing"
    return out


def _has_icd(df: pd.DataFrame, prefixes: tuple[str, ...]) -> pd.Series:
    hit = np.zeros(len(df), dtype=bool)
    for col in ("diag_1", "diag_2", "diag_3"):
        hit |= df[col].astype("string").str.startswith(prefixes).fillna(False).to_numpy()
    return pd.Series(hit.astype("int8"), index=df.index)


def load_uci_raw() -> pd.DataFrame:
    """Raw encounters: archive/real_world/uci_diabetes/diabetic_data.csv if present, else the UCI repository."""
    try:
        path = find_real_world_dir() / "uci_diabetes" / "diabetic_data.csv"
        return pd.read_csv(path, na_values="?", low_memory=False)
    except FileNotFoundError:
        from ucimlrepo import fetch_ucirepo
        return fetch_ucirepo(id=296).data.original.replace("?", np.nan)


def build_uci(raw: pd.DataFrame | None = None, verbose: bool = False) -> pd.DataFrame:
    """Raw UCI encounters -> modeling table (``UCI_FEATURES`` + target, patient id, raw 3-level label)."""
    raw = load_uci_raw() if raw is None else raw.copy()
    n0 = len(raw)
    raw = raw[~raw["discharge_disposition_id"].isin(DEATH_OR_HOSPICE)]
    n_death = n0 - len(raw)
    age = raw["age"].map(AGE_MIDPOINT).astype(float)
    keep = age.between(18, 100) & raw["gender"].isin(["Male", "Female"])
    raw, age = raw[keep], age[keep]
    if verbose:
        print(f"{n0:,} encounters -> drop {n_death:,} deaths/hospice -> drop {(~keep).sum():,} "
              f"under 18 or unknown sex -> {len(raw):,}")

    top_specialties = raw["medical_specialty"].value_counts().head(10).index
    spec = raw["medical_specialty"].where(raw["medical_specialty"].isin(top_specialties), "Other")
    meds = raw[ALL_MEDS]

    df = pd.DataFrame({
        GROUP: raw["patient_nbr"].astype(str),
        "encounter_id": raw["encounter_id"].astype(str),
        "age": age,
        "sex": raw["gender"],
        "race": raw["race"].fillna("Unknown"),
        "payer": raw["payer_code"].fillna("Unknown"),
        "medical_specialty": spec.mask(raw["medical_specialty"].isna(), "Unknown"),
        "admission_type": raw["admission_type_id"].map(ADMISSION_TYPE).fillna("other"),
        "admission_source": raw["admission_source_id"].map(ADMISSION_SOURCE).fillna("other"),
        "discharge_disposition": raw["discharge_disposition_id"].map(DISCHARGE_DISPOSITION).fillna("other"),
        **{c: raw[c].astype(int) for c in ["time_in_hospital", "num_lab_procedures", "num_procedures",
                                           "num_medications", "number_outpatient", "number_emergency",
                                           "number_inpatient", "number_diagnoses"]},
        **{f"{c}_group": _diag_group(raw[c]) for c in ["diag_1", "diag_2", "diag_3"]},
        "heart_failure": _has_icd(raw, ("428",)),
        "copd": _has_icd(raw, ("490", "491", "492", "493", "494", "495", "496")),
        "kidney": _has_icd(raw, ("585", "586")),
        "max_glu_serum": raw["max_glu_serum"].fillna("not_measured"),
        "A1Cresult": raw["A1Cresult"].fillna("not_measured"),
        **{m: raw[m] for m in COMMON_MEDS},
        "n_diabetes_meds": meds.ne("No").sum(axis=1).astype(int),
        "n_med_changes": meds.isin(["Up", "Down"]).sum(axis=1).astype(int),
        "change": raw["change"],
        "diabetesMed": raw["diabetesMed"],
        "readmitted": raw["readmitted"],
        TARGET: raw["readmitted"].eq("<30").astype("int8"),
    })
    cats = [c for c in UCI_FEATURES if df[c].dtype == object]
    df[cats] = df[cats].astype("category")
    return df.reset_index(drop=True)


def load_uci(verbose: bool = False) -> pd.DataFrame:
    """The UCI modeling table, cached as ``cleaned_data/uci_readmit.parquet`` after the first build."""
    from hospital_readmissions.synpuf import cache_dir
    path = cache_dir() / "uci_readmit.parquet"
    if path.exists():
        return pd.read_parquet(path)
    df = build_uci(verbose=verbose)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df
