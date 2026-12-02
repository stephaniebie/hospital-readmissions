# Hospital Readmission Prediction and Patient Profiling
CSCI 4502/5502 Data Mining (CU Boulder, Fall 2026) course project.

**Question:** What characteristics are most associated with hospital readmission within 30 days of discharge, can we predict it, and **do the same risk factors hold up across different datasets**, synthetic and real?

We started on CMS DE-SynPUF (synthetic Medicare claims, 2008–2010). Following the checkpoint feedback to bring in real data, we analyze each patient-level dataset **on its own terms and compare the results** (rows are never pooled):

- **Association and clustering** on SynPUF, UCI Diabetes and HDHI: which risk factors point the same way in all three, and whether each dataset has similar high-risk patient profiles.
- **Prediction** on SynPUF and UCI Diabetes: a tuned decision tree vs. a tuned random forest on each dataset's own features, then a comparison of how well each predicts and what drives the predictions.
- **Aggregate context** from CMS and California public readmission rates (hospital, state and demographic strata).

## Team

| Member | Section | GitHub | Focus |
|---|---|---|---|
| Ryan Kerwick | 4502 | RyanKerwick | Model tuning & comparison (SynPUF + UCI) |
| Tanmayee Potu | 4502 | TanmayeePotu | Model tuning & comparison (SynPUF + UCI) |
| Jeremy Varghese | 5502 | Jeva2021 | New datasets; association & clustering across datasets |
| Stephanie Bie | 5502 | stephaniebie | New datasets, label loaders, refactor for delivery |

**Final presentation: Thursday 12/3.**

## Quickstart

### 1. Clone and install
```bash
git clone https://github.com/stephaniebie/hospital-readmissions.git
cd hospital-readmissions
python -m venv venv
source venv/Scripts/activate        # Git Bash on Windows
# venv\Scripts\Activate.ps1         # PowerShell
# source venv/bin/activate          # macOS / Linux
pip install -e .[dev]
```
`pip install -e .` installs the shared package `hospital_readmissions` (in `src/`), which every notebook imports.

### 2. Data (never committed; downloaded and cached on first use)

| Dataset | Grain | Years | How it gets here |
|---|---|---|---|
| **CMS DE-SynPUF**, Sample 1 | hospital stay (Medicare, synthetic) | 2008–2010 | First `load_readmit()` / `load_synpuf()` call: finds the 5 CSVs in `archive/` (or downloads them with `kagglehub`), runs the cleaning pipeline in `synpuf.py` (about 1 minute), caches Parquet tables in `cleaned_data/` |
| **UCI Diabetes 130-US Hospitals** | encounter (diabetic patients, 130 US hospitals) | 1999–2008 | First `load_uci()` call: downloads from the UCI repository with `ucimlrepo`, caches `cleaned_data/uci_readmit.parquet` |
| **HDHI admissions** | admission (cardiology, one hospital in India) | 2017–2019 | `preprocessing.load_hdhi_data()` downloads it with `kagglehub` |
| CMS Unplanned Hospital Visits, CMS HRRP FY2026, California HCAI 30-day rates | hospital / state / demographic strata | recent | `python scripts/get_real_world_data.py` → `archive/real_world/` (aggregate only; used by `prototype.ipynb` and the EDA notebooks) |

Set `CMS_DATA_DIR` / `CMS_OUTPUT_DIR` to keep the raw or cleaned SynPUF files somewhere else.

### 3. Load data in a notebook
```python
# Prediction: each dataset with its own features
from hospital_readmissions.data import load_synpuf, patient_split, RECOMMENDED, TARGET
from hospital_readmissions.uci import load_uci, UCI_FEATURES

syn = load_synpuf()                  # 63,708 SynPUF stays (ages 18-100) x 49 columns
uci = load_uci()                     # 98,490 UCI encounters (deaths/hospice removed)
train, test = patient_split(syn)     # whole patients in train or test
X_train, y_train = train[RECOMMENDED], train[TARGET]

# Association / clustering: the three patient-level sources on 11 shared columns
from hospital_readmissions.preprocessing import load_harmonized_patient_sources
patient = load_harmonized_patient_sources()   # {"cms_synthetic": ..., "uci_diabetes": ..., "hdhi": ...}
```

### 4. Run the tests
```bash
pytest -q        # checks the SynPUF and UCI tables and the patient split; skipped if the data isn't built yet
```

## Repository map

```
README.md                        you are here
docs/
  CLUSTERING_ASSOCIATION.md      association + clustering pipeline and first-pass findings (Jeremy)
  PROJECT.md                     project overview from the proposal and checkpoint (pre-refactor, SynPUF only)
  DATA.md                        DE-SynPUF source files and cleaned tables (pre-refactor)
  FINAL_DELIVERABLES.md          final presentation / report / code checklist
notebooks/
  data-cleaning.ipynb            Phase 2 record: SynPUF cleaning with explanations, figures, cleaning log, data profile (code now in synpuf.py)
  feature_selection.ipynb        Phase 3 record: column meanings and the experiment behind the 27 RECOMMENDED features
  preprocessing.ipynb            readmission labels (<30 / >30 / NO) on SynPUF, UCI and HDHI (Stephanie)
  real_world_cms_eda.ipynb       CMS hospital-level readmission EDA (Stephanie)
  real_vs_synthetic_eda.ipynb    SynPUF vs. real-world sources: rates, strata, patterns (Stephanie, Jeremy)
  clustering_association.ipynb   associations, effect-size agreement and k-means profiles across the 3 sources (Jeremy)
  prototype.ipynb                end-to-end prototype incl. aggregate CMS / California benchmarks (Jeremy)
  model_tuning.ipynb             SynPUF: decision tree vs. random forest, tuning, imbalance, thresholds, efficiency, window length (Ryan, Tanmayee)
  model_tuning_uci.ipynb         UCI Diabetes: same analysis on UCI's own features + label sensitivity (Ryan, Tanmayee)
  model_comparison.ipynb         SynPUF vs. UCI: forest-vs-tree gap and top predictors side by side (Ryan, Tanmayee)
src/hospital_readmissions/
  defaults.py                    dataset sources and file names
  data.py                        SynPUF column dictionary, feature lists, load_readmit / load_synpuf, patient_split; real-world file readers
  synpuf.py                      DE-SynPUF cleaning pipeline (claims -> stays -> 30-day label -> modeling table); called by data.py on first load
  uci.py                         UCI Diabetes modeling table and its column decisions (UCI_ATTRIBUTES, UCI_FEATURES)
  preprocessing.py               label loaders for all sources + harmonizers onto shared columns
  analysis.py                    association tables, effect sizes, cluster profiles, cross-source matching
  modeling.py                    grouped-CV tuning, resampling, thresholds, metrics, timing, results saving
scripts/
  get_real_world_data.py         download the aggregate CMS / California files (+ UCI CSV) into archive/real_world/
  prepare_cms_readmissions.py    reshape the CMS hospital file (optional)
tests/                           data and split checks (pytest)
results/model_tuning/            metrics tables saved by the model notebooks (committed; part of the final zip)
```

`data-cleaning.ipynb` and `feature_selection.ipynb` are kept as executed records of Phases 2 and 3; they read the older cleaned tables and are not meant to be re-run. `synpuf.py` is a line-for-line port of the cleaning notebook, and `data.py` holds the column dictionary and feature lists from feature selection. The Phase 1 EDA notebook and the team doc were removed in the refactor and live in the `main` branch history.

## How we work

- **Branch, then pull request.** `git checkout -b <your-name>/<topic>`, commit, push, open a PR. Small PRs merge fast; anyone can approve.
- **Pull before you start.**
- **One notebook per task.** Two people editing the same `.ipynb` at once will conflict. Put shared code in `src/hospital_readmissions/` instead of copying it between notebooks.
- **Never commit data.** `archive/`, `data/`, `cleaned_data/`, `*.parquet` and `*.csv` are git-ignored, except the small results tables under `results/`.
- **Never pool datasets.** Model or summarize each source separately and compare the results.
- **Split by patient.** Use `patient_split` and grouped cross-validation so no patient is in both training and test.
- **Keep notebook outputs small.** Clear huge outputs before committing.
- **AI tools are allowed, but we must say how we used them** in the report appendix. Note it in your PR description as you go.

## Links

- Shared Google Drive folder: *Data Mining Project Hospital Readmissions* (proposal and checkpoint reports and slides, To Do doc)
- SynPUF: https://www.kaggle.com/datasets/anikannal/cms-synthetic-data
- UCI Diabetes 130-US Hospitals: https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008
- HDHI admissions: https://www.kaggle.com/datasets/ashishsahani/hospital-admissions-data
- CMS readmission data: https://data.cms.gov/provider-data/datasets?keyword%5B0%5D=Readmissions
- Team chat: Discord group "Data Mining Project"
