"""Clean the CMS DE-SynPUF files and build the 30-day readmission modeling table.

Port of the original ``notebooks/data-cleaning.ipynb`` (Phase 2). The notebook's
exploration and figures are in git history (``main``); this module keeps the steps
that change data, in the same order, and produces the same tables row for row.

Build only: notebooks load the tables through ``hospital_readmissions.data``
(``load_readmit`` / ``load_synpuf`` / ``load_table``), which calls ``build_and_save()`` here
the first time, when ``cleaned_data/`` does not exist yet.

Pipeline (each function's docstring says *why* the step exists):

1. ``clean_beneficiaries``  3 yearly files -> ``bene_year`` (patient x year) and ``bene_static`` (patient)
2. ``clean_inpatient``      claim segments -> ``ip_clean`` (one row per inpatient claim)
3. ``clean_outpatient``     claim segments -> ``op_clean`` (one row per outpatient claim, lean)
4. ``build_stays``          claims -> ``ip_stays`` (transfers and overlaps merged), 30-day label, eligibility flags
5. ``build_readmit_table``  eligible stays + patient features + prior-use features -> ``readmit_df``

Key decisions (see docs/PROJECT.md on main for the full list):

* The unit is a hospital **stay**, not a claim. Claims that overlap or start <= 1 day after
  the previous discharge are one stay (CMS transfer convention), otherwise a second claim of
  the same stay would look like a 1-day readmission.
* ``READMIT_30 = 1`` if the next admission is <= 30 days after **discharge**
  (CMS Hospital Readmissions Reduction Program definition).
* A 0 only counts if a readmission could have been seen: stays discharged after 2010-12-01
  (censored), stays where the patient died, and deaths within 30 days without a readmission
  are excluded (399 stays).
* Features use only information from **before admission** (prior stays / visits) or from the
  stay itself. Annual payment totals are left out because they include the readmission's cost.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from hospital_readmissions.defaults import SYNTHETIC_FILES, SYNTHETIC_SOURCE

REPO_ROOT = Path(__file__).resolve().parents[2]

STUDY_START = pd.Timestamp("2008-01-01")
STUDY_END = pd.Timestamp("2010-12-31")
TRANSFER_GAP_DAYS = 1      # same- or next-day admission = transfer / continuation of the same stay
READMIT_WINDOW_DAYS = 30

SEX_MAP = {"1": "M", "2": "F"}
RACE_MAP = {"1": "White", "2": "Black", "3": "Other", "5": "Hispanic"}
CHRONIC = ["SP_ALZHDMTA", "SP_CHF", "SP_CHRNKIDN", "SP_CNCR", "SP_COPD", "SP_DEPRESSN",
           "SP_DIABETES", "SP_ISCHMCHT", "SP_OSTEOPRS", "SP_RA_OA", "SP_STRKETIA"]
COVERAGE = ["BENE_HI_CVRAGE_TOT_MONS", "BENE_SMI_CVRAGE_TOT_MONS", "BENE_HMO_CVRAGE_TOT_MONS", "PLAN_CVRG_MOS_NUM"]
ANNUAL_AMOUNTS = [f"{p}_{s}" for s in ("IP", "OP", "CAR") for p in ("MEDREIMB", "BENRES", "PPPYMT")]
ER_HCPCS = ["99281", "99282", "99283", "99284", "99285"]

TABLES = ["bene_year", "bene_static", "ip_clean", "op_clean", "ip_stays", "readmit_df"]


# --------------------------------------------------------------------------- helpers

class CleaningLog(list):
    """Row counts before/after every step, so the report can show exactly what was removed."""

    def step(self, table, step, rows_before, rows_after, note=""):
        self.append({"table": table, "step": step, "rows_before": rows_before, "rows_after": rows_after,
                     "rows_removed": rows_before - rows_after, "note": note})

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self)


def to_date(s: pd.Series) -> pd.Series:
    """DE-SynPUF dates are YYYYMMDD text; blanks and invalid values become NaT."""
    return pd.to_datetime(s, format="%Y%m%d", errors="coerce")


def _month_idx(s: pd.Series) -> pd.Series:
    # Death (and birth) dates are always the 1st of a month, so deaths are compared by month.
    return s.dt.year * 12 + s.dt.month


def find_raw_dir(download: bool = True) -> Path:
    """Folder holding the 5 raw CSVs: $CMS_DATA_DIR, archive/, or a kagglehub download."""
    candidates = [Path(os.environ["CMS_DATA_DIR"])] if os.environ.get("CMS_DATA_DIR") else []
    candidates += [REPO_ROOT / "archive", Path("archive")]
    for c in candidates:
        if all((c / f).exists() for f in SYNTHETIC_FILES.values()):
            return c
    if not download:
        raise FileNotFoundError(f"Raw DE-SynPUF CSVs not found in {[str(c) for c in candidates]}")
    import kagglehub
    return Path(kagglehub.dataset_download(SYNTHETIC_SOURCE))


def read_raw(data_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """Read every file as text. Letting pandas guess types turns ICD-9 '0389' into 389 and dates into floats."""
    data_dir = Path(data_dir) if data_dir else find_raw_dir()
    return {key: pd.read_csv(data_dir / name, dtype=str) for key, name in SYNTHETIC_FILES.items()}


# --------------------------------------------------------------------------- 1. beneficiaries

def clean_beneficiaries(raw: dict[str, pd.DataFrame], log: CleaningLog):
    """Stack the 3 yearly files into ``bene_year`` and collapse to ``bene_static``.

    * CMS codes chronic conditions 1 = yes, 2 = no; recoded to 1/0 so "bigger" means "has it".
    * Zero-coverage patient-years are flagged (``ZERO_COVERAGE``), not dropped: they still own
      some admissions that would vanish in the claims join.
    * Negative and very large annual amounts are kept (small refunds; real heavy tails).
    * Static fields never disagree across years; the death date is only filled in the death
      year, so ``bene_static`` takes the single non-blank one.
    """
    b = pd.concat([raw[f"bene_{yr}"].assign(YEAR=yr) for yr in (2008, 2009, 2010)], ignore_index=True)
    assert not b.duplicated(["DESYNPUF_ID", "YEAR"]).any()
    log.step("bene_year", "stack 2008/2009/2010 files", len(b), len(b), "no rows dropped; no duplicate (ID, YEAR)")

    by = b.copy()
    by["BENE_BIRTH_DT"] = to_date(by["BENE_BIRTH_DT"])
    by["BENE_DEATH_DT"] = to_date(by["BENE_DEATH_DT"])
    for raw_col, new_col, mapping in [("BENE_SEX_IDENT_CD", "SEX", SEX_MAP), ("BENE_RACE_CD", "RACE", RACE_MAP)]:
        by[new_col] = pd.Categorical(by[raw_col].map(mapping), categories=list(mapping.values()))
    by = by.drop(columns=["BENE_SEX_IDENT_CD", "BENE_RACE_CD"])
    by["ESRD"] = by["BENE_ESRD_IND"].map({"Y": 1, "0": 0}).astype("int8")
    by = by.drop(columns="BENE_ESRD_IND")
    for c in CHRONIC:
        assert set(by[c].unique()) <= {"1", "2"}, f"unexpected code in {c}"
        by[c] = by[c].map({"1": 1, "2": 0}).astype("int8")
    by["N_CHRONIC"] = by[CHRONIC].sum(axis=1).astype("int8")
    by["SP_STATE_CODE"] = by["SP_STATE_CODE"].str.zfill(2)
    by["BENE_COUNTY_CD"] = by["BENE_COUNTY_CD"].str.zfill(3)

    for c in COVERAGE:
        by[c] = pd.to_numeric(by[c]).astype("int8")
    by["ZERO_COVERAGE"] = (by[COVERAGE] == 0).all(axis=1).astype("int8")
    log.step("bene_year", "flag ZERO_COVERAGE", len(by), len(by), "rows kept; flag column added")

    for c in ANNUAL_AMOUNTS:
        by[c] = pd.to_numeric(by[c]).astype("float64")

    bene_year = by[["DESYNPUF_ID", "YEAR", "BENE_BIRTH_DT", "BENE_DEATH_DT", "SEX", "RACE", "ESRD",
                    "SP_STATE_CODE", "BENE_COUNTY_CD"] + COVERAGE + ["ZERO_COVERAGE"] + CHRONIC
                   + ["N_CHRONIC"] + ANNUAL_AMOUNTS].sort_values(["DESYNPUF_ID", "YEAR"]).reset_index(drop=True)
    bene_year["YEAR"] = bene_year["YEAR"].astype("int16")
    log.step("bene_year", "final table", len(b), len(bene_year), "one row per (DESYNPUF_ID, YEAR); nothing dropped")

    g = bene_year.groupby("DESYNPUF_ID", observed=True)
    bene_static = g.agg(
        BIRTH_DT=("BENE_BIRTH_DT", "last"),
        DEATH_DT=("BENE_DEATH_DT", "min"),
        SEX=("SEX", "last"),
        RACE=("RACE", "last"),
        SP_STATE_CODE=("SP_STATE_CODE", "last"),
        BENE_COUNTY_CD=("BENE_COUNTY_CD", "last"),
        ESRD_EVER=("ESRD", "max"),
        FIRST_YEAR=("YEAR", "min"),
        LAST_YEAR=("YEAR", "max"),
    ).reset_index()
    bene_static["DIED"] = bene_static["DEATH_DT"].notna().astype("int8")
    for c in ["FIRST_YEAR", "LAST_YEAR"]:
        bene_static[c] = bene_static[c].astype("int16")
    bene_static["ESRD_EVER"] = bene_static["ESRD_EVER"].astype("int8")
    assert bene_static["DESYNPUF_ID"].is_unique
    log.step("bene_static", "collapse bene_year to one row per patient", len(bene_year), len(bene_static),
             "rows merged by patient, not dropped; birth/sex/race/state/county identical across years")
    return bene_year, bene_static


# --------------------------------------------------------------------------- 2. inpatient claims

def _clean_code(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)
    return s.mask(s.isin(["", "nan", "NaN", "None"])).astype(object)


def clean_inpatient(raw_ip: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    """One row per inpatient claim with trustworthy dates.

    * The 45 HCPCS columns are 100% empty on inpatient claims and are dropped.
    * SEGMENT 2 rows are continuations: same discharge, own payment, but an admission date that
      is always "discharge - 35 days" (a synthetic-data cap). Dates and codes come from
      segment 1; payments are summed (per-diem = max, yearly deductible = first).
    * ``LOS_DAYS`` is capped at 35 in this data (flag ``LOS_AT_CAP``); discharge dates, which
      drive the label, are unaffected.
    * Codes stay strings (leading zeros, V/E prefixes). DRG 000/OTH -> ``DRG_UNGROUPED``.
    """
    ip = raw_ip.copy()
    ip = ip.drop(columns=[c for c in ip.columns if ip[c].isna().all()])

    ip_before = len(ip)
    ip["SEGMENT"] = ip["SEGMENT"].astype(int)
    ip = ip.sort_values(["CLM_ID", "SEGMENT"], kind="stable")
    money_sum = ["CLM_PMT_AMT", "NCH_PRMRY_PYR_CLM_PD_AMT", "NCH_BENE_PTA_COINSRNC_LBLTY_AM", "NCH_BENE_BLOOD_DDCTBL_LBLTY_AM"]
    money_max = ["CLM_PASS_THRU_PER_DIEM_AMT"]
    for c in money_sum + money_max + ["NCH_BENE_IP_DDCTBL_AMT", "CLM_UTLZTN_DAY_CNT"]:
        ip[c] = pd.to_numeric(ip[c], errors="coerce")
    agg = {c: "first" for c in ip.columns if c != "CLM_ID"}     # 'first' non-missing = segment 1
    agg.update({c: "sum" for c in money_sum})
    agg.update({c: "max" for c in money_max})
    agg["SEGMENT"] = "size"
    ip = ip.groupby("CLM_ID", sort=False).agg(agg).reset_index().rename(columns={"SEGMENT": "N_SEGMENTS"})
    assert ip["CLM_ID"].is_unique
    log.step("inpatient", "collapse SEGMENT 1+2 into one row per CLM_ID", ip_before, len(ip),
             "dates/codes from segment 1, payments summed")

    for c in ["CLM_FROM_DT", "CLM_THRU_DT", "CLM_ADMSN_DT", "NCH_BENE_DSCHRG_DT"]:
        ip[c] = to_date(ip[c])
    ip["ADMSN_DT"] = ip["CLM_ADMSN_DT"].fillna(ip["CLM_FROM_DT"])
    ip["DSCHRG_DT"] = ip["NCH_BENE_DSCHRG_DT"].fillna(ip["CLM_THRU_DT"])
    ip["LOS_DAYS"] = (ip["DSCHRG_DT"] - ip["ADMSN_DT"]).dt.days

    no_dates = ip["ADMSN_DT"].isna() | ip["DSCHRG_DT"].isna()
    neg_los = ip["LOS_DAYS"] < 0
    out_window = (ip["DSCHRG_DT"] < STUDY_START) | (ip["DSCHRG_DT"] > STUDY_END) | (ip["ADMSN_DT"] > STUDY_END)
    for mask, label in [(no_dates, "drop claims with no usable admission/discharge dates"),
                        (neg_los & ~no_dates, "drop claims with discharge before admission"),
                        (out_window & ~no_dates & ~neg_los, "drop claims outside the 2008-2010 window")]:
        before = len(ip)
        ip = ip[~mask.reindex(ip.index, fill_value=False)]
        log.step("inpatient", label, before, len(ip))

    ip["ADMSN_BEFORE_STUDY"] = ip["ADMSN_DT"] < STUDY_START     # late-2007 admissions: kept, flagged
    ip["LOS_AT_CAP"] = ip["LOS_DAYS"] >= 35
    ip["LOS_DAYS"] = ip["LOS_DAYS"].astype(int)
    ip = ip.drop(columns=["CLM_ADMSN_DT", "NCH_BENE_DSCHRG_DT"]).reset_index(drop=True)
    ip["PMT_NEGATIVE"] = ip["CLM_PMT_AMT"] < 0                 # small adjustments: kept, flagged

    npi_cols = ["AT_PHYSN_NPI", "OP_PHYSN_NPI", "OT_PHYSN_NPI"]
    dx_cols = [f"ICD9_DGNS_CD_{i}" for i in range(1, 11)]
    px_cols = [f"ICD9_PRCDR_CD_{i}" for i in range(1, 7)]
    for c in ["PRVDR_NUM"] + npi_cols + ["CLM_DRG_CD", "ADMTNG_ICD9_DGNS_CD"] + dx_cols + px_cols:
        ip[c] = _clean_code(ip[c])

    ip["N_DX"] = ip[dx_cols].notna().sum(axis=1)
    ip["N_PRCDR"] = ip[px_cols].notna().sum(axis=1)
    # procedure slots 2-6 often hold diagnosis-looking codes (synthetic artifact); count real-looking ones too
    ip["N_PRCDR_VALID"] = sum(ip[c].str.fullmatch(r"\d{3,4}").eq(True).astype(int) for c in px_cols)
    ip["DRG_UNGROUPED"] = ip["CLM_DRG_CD"].isin(["000", "OTH"])

    id_cols = ["DESYNPUF_ID", "CLM_ID", "N_SEGMENTS"]
    date_out = ["CLM_FROM_DT", "CLM_THRU_DT", "ADMSN_DT", "DSCHRG_DT", "LOS_DAYS", "LOS_AT_CAP", "ADMSN_BEFORE_STUDY"]
    amt_out = ["CLM_PMT_AMT", "PMT_NEGATIVE", "NCH_PRMRY_PYR_CLM_PD_AMT", "CLM_PASS_THRU_PER_DIEM_AMT",
               "NCH_BENE_IP_DDCTBL_AMT", "NCH_BENE_PTA_COINSRNC_LBLTY_AM", "NCH_BENE_BLOOD_DDCTBL_LBLTY_AM",
               "CLM_UTLZTN_DAY_CNT"]
    ip_clean = ip[id_cols + date_out + ["PRVDR_NUM"] + npi_cols + amt_out
                  + ["CLM_DRG_CD", "DRG_UNGROUPED", "ADMTNG_ICD9_DGNS_CD"] + dx_cols + px_cols
                  + ["N_DX", "N_PRCDR", "N_PRCDR_VALID"]].copy()
    ip_clean["N_SEGMENTS"] = ip_clean["N_SEGMENTS"].astype(int)
    ip_clean = ip_clean.sort_values(["DESYNPUF_ID", "ADMSN_DT", "CLM_ID"]).reset_index(drop=True)
    assert ip_clean["CLM_ID"].is_unique and (ip_clean["LOS_DAYS"] >= 0).all()
    return ip_clean


# --------------------------------------------------------------------------- 3. outpatient claims

def clean_outpatient(raw_op: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    """Lean table of outpatient claims, used only to count care *before* an admission.

    * Segment 2 rows have no dates and a placeholder 'OTHER' diagnosis: amounts and code
      counts are summed into segment 1; orphan segment-2 rows (no segment 1) can't be placed in
      time and are dropped.
    * The wide code lists become counts plus ``ER_VISIT`` (HCPCS 99281-99285), a known risk marker.
    """
    dx_cols = [c for c in raw_op.columns if c.startswith("ICD9_DGNS_CD_")]
    pr_cols = [c for c in raw_op.columns if c.startswith("ICD9_PRCDR_CD_")]
    hc_cols = [c for c in raw_op.columns if c.startswith("HCPCS_CD_")]
    amt_cols = ["CLM_PMT_AMT", "NCH_PRMRY_PYR_CLM_PD_AMT", "NCH_BENE_BLOOD_DDCTBL_LBLTY_AM",
                "NCH_BENE_PTB_DDCTBL_AMT", "NCH_BENE_PTB_COINSRNC_AMT"]
    n0 = len(raw_op)

    work = raw_op.drop_duplicates()
    log.step("outpatient", "drop exact duplicate rows", n0, len(work), "none present in Sample 1")

    seg = pd.DataFrame({"CLM_ID": work["CLM_ID"].to_numpy()})
    seg["N_DX"] = (work[dx_cols].notna() & work[dx_cols].ne("OTHER")).sum(axis=1).to_numpy()
    seg["N_PRCDR"] = work[pr_cols].notna().sum(axis=1).to_numpy()
    seg["N_HCPCS"] = work[hc_cols].notna().sum(axis=1).to_numpy()
    seg["ER_VISIT"] = work[hc_cols].isin(ER_HCPCS).any(axis=1).to_numpy()
    for c in amt_cols:
        seg[c] = pd.to_numeric(work[c], errors="coerce").to_numpy()
    per_claim = seg.groupby("CLM_ID", sort=False).agg(
        {**{c: "sum" for c in amt_cols}, "N_DX": "sum", "N_PRCDR": "sum", "N_HCPCS": "sum", "ER_VISIT": "max"})
    del seg

    base = work.loc[work["SEGMENT"] == "1", ["DESYNPUF_ID", "CLM_ID", "CLM_FROM_DT", "CLM_THRU_DT", "PRVDR_NUM"]].copy()
    dx_first = work.loc[base.index, dx_cols].where(lambda d: d.ne("OTHER"))
    base["ICD9_DGNS_CD_1"] = dx_first.bfill(axis=1).iloc[:, 0]       # first real diagnosis
    base = base.drop_duplicates("CLM_ID")
    op = base.join(per_claim, on="CLM_ID").reset_index(drop=True)
    log.step("outpatient", "collapse segments to one row per CLM_ID", n0, len(op),
             "kept segment-1 identity/dates; summed amounts; orphan segment-2 rows dropped")

    op["CLM_FROM_DT"] = to_date(op["CLM_FROM_DT"])
    op["CLM_THRU_DT"] = to_date(op["CLM_THRU_DT"])
    n = len(op)
    op = op[op["CLM_FROM_DT"].notna() & op["CLM_THRU_DT"].notna()]
    log.step("outpatient", "drop claims with missing/invalid dates", n, len(op))
    n = len(op)
    op = op[op["CLM_THRU_DT"] >= op["CLM_FROM_DT"]]
    log.step("outpatient", "drop claims with THRU before FROM", n, len(op))
    n = len(op)
    op = op[(op["CLM_THRU_DT"] >= STUDY_START) & (op["CLM_FROM_DT"] <= STUDY_END)]
    log.step("outpatient", "drop claims entirely outside 2008-2010", n, len(op), "claims straddling 2008-01-01 are kept")
    op = op.reset_index(drop=True)
    op["PMT_NEGATIVE"] = op["CLM_PMT_AMT"] < 0

    for c in amt_cols:
        op[c] = op[c].astype("float32")
    for c in ["N_DX", "N_PRCDR", "N_HCPCS"]:
        op[c] = op[c].astype("int16")
    op["PRVDR_NUM"] = op["PRVDR_NUM"].astype("category")
    op["ICD9_DGNS_CD_1"] = op["ICD9_DGNS_CD_1"].astype("category")
    return op[["DESYNPUF_ID", "CLM_ID", "CLM_FROM_DT", "CLM_THRU_DT", "PRVDR_NUM", "ICD9_DGNS_CD_1"] + amt_cols
              + ["N_DX", "N_PRCDR", "N_HCPCS", "ER_VISIT", "PMT_NEGATIVE"]]


# --------------------------------------------------------------------------- 4. stays + label

def build_stays(ip_clean: pd.DataFrame, bene_year: pd.DataFrame, bene_static: pd.DataFrame,
                log: CleaningLog, transfer_gap_days: int = TRANSFER_GAP_DAYS,
                window_days: int = READMIT_WINDOW_DAYS) -> pd.DataFrame:
    """Merge claims into stays, label 30-day readmission, and flag stays whose outcome is unobservable.

    ``ELIGIBLE_INDEX = 0`` when the patient died in the stay (month-level), the discharge is too
    close to the end of the data to see 30 days of follow-up, or the patient died within 30 days
    without a readmission. In those cases a 0 would mean "not observed", not "not readmitted".
    """
    ip = ip_clean.copy()
    n = len(ip)
    ip = ip[ip["DESYNPUF_ID"].isin(bene_static["DESYNPUF_ID"])].copy()
    log.step("ip_clean", "drop claims of patients missing from beneficiary files", n, len(ip),
             "no beneficiary row -> no demographics/date-of-death check possible")
    ip = ip.merge(bene_static[["DESYNPUF_ID", "DEATH_DT"]], on="DESYNPUF_ID", how="left")
    after_death = ip["DEATH_DT"].notna() & (_month_idx(ip["ADMSN_DT"]) > _month_idx(ip["DEATH_DT"]))
    n = len(ip)
    ip = ip[~after_death].copy()
    log.step("ip_clean", "drop claims admitted after the death month", n, len(ip),
             "month-level comparison because death dates are always the 1st of a month")

    ip = ip.sort_values(["DESYNPUF_ID", "ADMSN_DT", "DSCHRG_DT", "CLM_ID"]).reset_index(drop=True)
    origin = pd.Timestamp("2000-01-01")
    adm = (ip["ADMSN_DT"] - origin).dt.days
    dis = (ip["DSCHRG_DT"] - origin).dt.days
    pid = ip["DESYNPUF_ID"]
    prev_max_dis = dis.groupby(pid).cummax().groupby(pid).shift(1)   # latest earlier discharge
    gap_days = adm - prev_max_dis                                     # negative = overlap
    ip["STAY_ID"] = (gap_days.isna() | (gap_days > transfer_gap_days)).cumsum().astype("int64")

    first = ip.groupby("STAY_ID", sort=True).first()
    agg = ip.groupby("STAY_ID", sort=True).agg(
        ADMSN_DT=("ADMSN_DT", "min"),
        DSCHRG_DT=("DSCHRG_DT", "max"),
        TOTAL_PMT=("CLM_PMT_AMT", "sum"),
        N_CLAIMS=("CLM_ID", "size"),
        ANY_PMT_NEGATIVE=("PMT_NEGATIVE", "max"),
        ADMSN_BEFORE_STUDY=("ADMSN_BEFORE_STUDY", "max"),
    )
    stays = first[["DESYNPUF_ID", "PRVDR_NUM", "CLM_DRG_CD", "DRG_UNGROUPED", "ADMTNG_ICD9_DGNS_CD",
                   "ICD9_DGNS_CD_1", "N_DX", "N_PRCDR"]].join(agg).reset_index()
    stays["LOS_DAYS"] = (stays["DSCHRG_DT"] - stays["ADMSN_DT"]).dt.days.astype("int16")
    stays["N_CLAIMS"] = stays["N_CLAIMS"].astype("int16")
    stays = stays.sort_values(["DESYNPUF_ID", "ADMSN_DT", "DSCHRG_DT"]).reset_index(drop=True)
    log.step("ip_stays", "merge overlapping / same-or-next-day claims into stays", len(ip), len(stays),
             f"TRANSFER_GAP_DAYS={transfer_gap_days}; stay = min admit, max discharge, summed payment, codes from first claim")

    next_admit = stays.groupby("DESYNPUF_ID")["ADMSN_DT"].shift(-1)
    stays["DAYS_TO_NEXT_ADMIT"] = (next_admit - stays["DSCHRG_DT"]).dt.days
    stays["READMIT_30"] = (stays["DAYS_TO_NEXT_ADMIT"] <= window_days).astype("int8")   # NaN -> 0
    assert (stays["DAYS_TO_NEXT_ADMIT"].dropna() >= 0).all()

    stays = stays.merge(bene_static[["DESYNPUF_ID", "DEATH_DT"]], on="DESYNPUF_ID", how="left")
    has_death = stays["DEATH_DT"].notna()
    stays["DIED_IN_STAY"] = (has_death & (_month_idx(stays["DEATH_DT"]) <= _month_idx(stays["DSCHRG_DT"]))).astype("int8")
    stays["CENSORED_NO_FOLLOWUP"] = (stays["DSCHRG_DT"] > STUDY_END - pd.DateOffset(days=window_days)).astype("int8")
    days_to_death = (stays["DEATH_DT"] - stays["DSCHRG_DT"]).dt.days
    stays["DIED_30D_NO_READMIT"] = (has_death & (stays["DIED_IN_STAY"] == 0) & (days_to_death <= window_days)
                                    & (stays["READMIT_30"] == 0)).astype("int8")
    stays = stays.drop(columns="DEATH_DT")
    flags = ["DIED_IN_STAY", "CENSORED_NO_FOLLOWUP", "DIED_30D_NO_READMIT"]
    stays["ELIGIBLE_INDEX"] = (stays[flags].sum(axis=1) == 0).astype("int8")
    left = len(stays)
    for i, f in enumerate(flags):
        keep = int((stays[flags[: i + 1]].sum(axis=1) == 0).sum())
        log.step("ip_stays", f"index eligibility: exclude {f}", left, keep)
        left = keep
    return stays


# --------------------------------------------------------------------------- 5. modeling table

def _icd9_category(s: pd.Series) -> pd.Series:
    """One level up the ICD-9 hierarchy: first 3 characters (4 for E-codes)."""
    s = s.astype(str)
    return s.where(s == "MISSING", np.where(s.str.startswith("E"), s.str[:4], s.str[:3]))


def build_readmit_table(ip_stays: pd.DataFrame, bene_year: pd.DataFrame, bene_static: pd.DataFrame,
                        op_clean: pd.DataFrame) -> pd.DataFrame:
    """One row per eligible index stay with stay, patient and prior-use features.

    * Patient features come from the beneficiary row of the **discharge** year (late-2007
      admissions have no admission-year row).
    * Prior use counts only records dated 1-365 days **before** the admission (no leakage).
    * ``N_CHRONIC_PREV_YEAR`` is the leakage-safe illness burden: same-year chronic flags are
      annual and can be switched on by the readmission itself. Missing for 2008 discharges.
    * Annual payment totals are not joined at all (they include the readmission).
    """
    idx = ip_stays.loc[ip_stays["ELIGIBLE_INDEX"] == 1].copy()
    idx = idx.merge(bene_static[["DESYNPUF_ID", "BIRTH_DT", "SEX", "RACE", "SP_STATE_CODE"]], on="DESYNPUF_ID", how="left")
    idx["AGE"] = ((idx["ADMSN_DT"] - idx["BIRTH_DT"]).dt.days / 365.25).round(1)
    idx["DSCHRG_YEAR"] = idx["DSCHRG_DT"].dt.year.astype("int16")
    by_cols = ["DESYNPUF_ID", "YEAR", "ESRD", "N_CHRONIC", "ZERO_COVERAGE"] + COVERAGE + CHRONIC
    idx = idx.merge(bene_year[by_cols].rename(columns={"YEAR": "DSCHRG_YEAR"}), on=["DESYNPUF_ID", "DSCHRG_YEAR"], how="left")
    idx["OBS_HISTORY_DAYS"] = (idx["ADMSN_DT"] - STUDY_START).dt.days.clip(0, 365).astype("int16")

    ref = idx[["STAY_ID", "DESYNPUF_ID", "ADMSN_DT"]]
    prev = ref.merge(ip_stays[["DESYNPUF_ID", "STAY_ID", "DSCHRG_DT"]].rename(columns={"STAY_ID": "PREV_STAY_ID"}),
                     on="DESYNPUF_ID")
    prev["days_before"] = (prev["ADMSN_DT"] - prev["DSCHRG_DT"]).dt.days
    prior_ip = prev[prev["days_before"].between(1, 365)].groupby("STAY_ID").size().rename("PRIOR_IP_STAYS_365")

    op_small = op_clean.loc[op_clean["DESYNPUF_ID"].isin(idx["DESYNPUF_ID"]),
                            ["DESYNPUF_ID", "CLM_FROM_DT", "CLM_PMT_AMT", "ER_VISIT"]]
    op = ref.merge(op_small, on="DESYNPUF_ID")
    op["days_before"] = (op["ADMSN_DT"] - op["CLM_FROM_DT"]).dt.days
    op = op[op["days_before"].between(1, 365)].copy()
    op["in30"] = op["days_before"] <= 30
    op["pmt"] = op["CLM_PMT_AMT"].astype("float64")
    op["er"] = op["ER_VISIT"].astype("int8")
    prior_op = op.groupby("STAY_ID").agg(
        PRIOR_OP_VISITS_365=("DESYNPUF_ID", "size"),
        PRIOR_OP_VISITS_30=("in30", "sum"),
        PRIOR_OP_PMT_365=("pmt", "sum"),
        PRIOR_ER_VISITS_365=("er", "sum"),
    )
    df = (idx.merge(prior_ip, left_on="STAY_ID", right_index=True, how="left")
             .merge(prior_op, left_on="STAY_ID", right_index=True, how="left"))
    prior_cols = ["PRIOR_IP_STAYS_365", "PRIOR_OP_VISITS_30", "PRIOR_OP_VISITS_365", "PRIOR_OP_PMT_365", "PRIOR_ER_VISITS_365"]
    df[prior_cols] = df[prior_cols].fillna(0)           # no earlier record = zero earlier use
    for c in ["PRIOR_IP_STAYS_365", "PRIOR_OP_VISITS_30", "PRIOR_OP_VISITS_365", "PRIOR_ER_VISITS_365"]:
        df[c] = df[c].astype("int16")

    front = ["STAY_ID", "DESYNPUF_ID", "ADMSN_DT", "DSCHRG_DT", "READMIT_30", "DAYS_TO_NEXT_ADMIT"]
    df = df[front + [c for c in df.columns if c not in front]]
    df = df.drop(columns=["BIRTH_DT", "DSCHRG_YEAR", "DIED_IN_STAY", "CENSORED_NO_FOLLOWUP",
                          "DIED_30D_NO_READMIT", "ELIGIBLE_INDEX"]).reset_index(drop=True)

    prev_year = bene_year[["DESYNPUF_ID", "YEAR", "N_CHRONIC"]].rename(columns={"YEAR": "_PY", "N_CHRONIC": "N_CHRONIC_PREV_YEAR"})
    df = (df.assign(_PY=df["DSCHRG_DT"].dt.year - 1)
            .merge(prev_year, on=["DESYNPUF_ID", "_PY"], how="left").drop(columns="_PY"))

    for c in ["CLM_DRG_CD", "ADMTNG_ICD9_DGNS_CD", "ICD9_DGNS_CD_1", "PRVDR_NUM", "SP_STATE_CODE"]:
        df[c] = df[c].astype("object").where(df[c].notna(), "MISSING")     # a missing code is information
    assert df.drop(columns=["DAYS_TO_NEXT_ADMIT", "N_CHRONIC_PREV_YEAR"]).isna().sum().sum() == 0
    df["DX1_CAT"] = _icd9_category(df["ICD9_DGNS_CD_1"])
    df["ADMTNG_DX_CAT"] = _icd9_category(df["ADMTNG_ICD9_DGNS_CD"])
    return df


# --------------------------------------------------------------------------- orchestration + cache

def build_all(data_dir: Path | None = None, verbose: bool = False) -> dict[str, pd.DataFrame]:
    """Run the full pipeline. Returns the 6 tables plus ``cleaning_log``."""
    log = CleaningLog()
    say = print if verbose else (lambda *a, **k: None)
    say("Reading raw DE-SynPUF CSVs...")
    raw = read_raw(data_dir)
    say("Cleaning beneficiaries...")
    bene_year, bene_static = clean_beneficiaries(raw, log)
    say("Cleaning inpatient claims...")
    ip_clean = clean_inpatient(raw["inpatient"], log)
    say("Cleaning outpatient claims...")
    op_clean = clean_outpatient(raw["outpatient"], log)
    del raw
    say("Building stays and the readmission label...")
    ip_stays = build_stays(ip_clean, bene_year, bene_static, log)
    readmit_df = build_readmit_table(ip_stays, bene_year, bene_static, op_clean)
    say(f"readmit_df: {len(readmit_df):,} stays, {readmit_df['READMIT_30'].mean():.2%} readmitted within 30 days")
    return {"bene_year": bene_year, "bene_static": bene_static, "ip_clean": ip_clean, "op_clean": op_clean,
            "ip_stays": ip_stays, "readmit_df": readmit_df, "cleaning_log": log.to_frame()}


def _prep_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    """Parquet needs one type per column: make mixed object columns plain strings."""
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object:
            non_null = out[c].dropna()
            if len(non_null) and not non_null.map(lambda v: isinstance(v, str)).all():
                out[c] = out[c].where(out[c].isna(), out[c].astype(str))
    return out


def cache_dir() -> Path:
    """Where cleaned tables are written/read: $CMS_OUTPUT_DIR, else cleaned_data/ at the repo root."""
    return Path(os.environ.get("CMS_OUTPUT_DIR", REPO_ROOT / "cleaned_data"))


def build_and_save(data_dir: Path | None = None, out_dir: Path | None = None, verbose: bool = True) -> Path:
    """Build every table and write them as Parquet (keeps dtypes; ICD-9 codes keep leading zeros)."""
    out_dir = Path(out_dir) if out_dir else cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = build_all(data_dir, verbose=verbose)
    for name in TABLES:
        _prep_for_parquet(tables[name]).to_parquet(out_dir / f"{name}.parquet", index=False)
    tables["cleaning_log"].to_csv(out_dir / "cleaning_log.csv", index=False)
    if verbose:
        print("Saved to", out_dir)
    return out_dir
