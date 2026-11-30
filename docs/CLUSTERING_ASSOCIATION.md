# Clustering & association pipeline

Quick guide for extending the patient-level pattern mining work.

**Branch:** `clustering-from-prototype` (branched off `refactor` so label loaders stay intact).

**Research rule:** analyze each dataset on its own terms, then compare directions / profiles. Do **not** concatenate SynPUF + UCI + HDHI into one pooled model.

---

## Status vs the original ask

| What | Where |
|---|---|
| Add `<30` / `>30` / `NO` readmission labels on 3 sources | `preprocessing.py` loaders + `notebooks/preprocessing.ipynb` |
| Notebook that loads those labeled frames | `notebooks/preprocessing.ipynb` |
| Clustering / association pattern mining on the 3 DFs | `analysis.py` + `notebooks/clustering_association.ipynb` |

---

## File map

### `src/hospital_readmissions/defaults.py`
Source IDs / paths for Kaggle SynPUF, UCI, and HDHI. Change these if a dataset path moves.

### `src/hospital_readmissions/data.py`
Shared table I/O:
- SynPUF cleaned stay table (`load_readmit`) with readable column names
- Real-world aggregate readers (CMS unplanned visits, HRRP, California HCAI)
- `list_cross_dataset_sources()` for path checks

**Why:** keep parquet / CSV loading in one place so notebooks don’t hardcode paths.

### `src/hospital_readmissions/preprocessing.py`
Two layers:

1. **Label loaders** (from `refactor`)
   - `load_synthetic_data`, `load_uci_data`, `load_hdhi_data`
   - Add `readmitted` (`<30` / `>30` / `NO` / …) and `readmitted_30d`

2. **Harmonizers** (for comparison)
   - `clean_cms_synthetic`, `clean_uci_encounters`, `clean_hdhi_encounters`
   - Map each source onto shared conceptual columns (`age`, `sex`, `heart_failure`, …)
   - `load_harmonized_patient_sources()` → the 3 patient-level frames ready for mining
   - `load_all_cleaned()` → patient-level + aggregate CMS/CA tables (used by `prototype.ipynb`)

**Why:** raw schemas differ (CMS claims vs UCI encounters vs HDHI cardiology). Harmonize for *comparable summaries*, not for row pooling.

**HDHI caveat:** no COPD / prior-utilization fields. Helpers skip missing columns; association verdicts mark them `unavailable`.

### `src/hospital_readmissions/analysis.py`
Reusable mining helpers (one source at a time):
- `audit_source`, `eda_report` — base rates and subgroup tables (with **n**)
- `association_table`, `compare_associations` — rate differences + consistent/mixed verdicts
- `compare_pattern_rates` — side-by-side binned rates
- `effect_size_table`, `effect_size_agreement` — signed rate diffs + Spearman / direction agreement between two sources
- `restrict_readmitted_labels`, `association_label_sensitivity` — re-run associations on `<30` vs `NO` only (drop `>30`)
- `cluster_profiles` — KMeans within a source, then profile readmission by cluster
- `match_cluster_profiles` — cosine match of standardized cluster means across sources
- `fit_baselines` — optional logistic / shallow tree (used in `prototype.ipynb`)

**Why:** keep algorithms in `src/` so notebooks stay thin and teammates can call the same functions.

### Notebooks

| Notebook | Role |
|---|---|
| `notebooks/preprocessing.ipynb` | Demo of label loaders only |
| `notebooks/clustering_association.ipynb` | **Main entry** for association + clustering on the 3 DFs |
| `notebooks/prototype.ipynb` | Fuller pipeline (baselines + CMS/CA aggregate benchmarks) |

Outputs from the clustering notebook land in `notebooks/plots/clustering_association/`.

---

## How to run

From repo root (or the `notebooks/` folder with the project kernel):

```python
from hospital_readmissions.preprocessing import load_harmonized_patient_sources, DatasetSpec, COMMON_MODEL_FEATURES
from hospital_readmissions.analysis import association_table, compare_associations, cluster_profiles

patient = load_harmonized_patient_sources(verbose=True)
assoc = {n: association_table(df, n) for n, df in patient.items()}
compare_associations(assoc)

for name, df in patient.items():
    cluster_profiles(df, DatasetSpec(name=name, features=COMMON_MODEL_FEATURES), k=4)
```

Or open `notebooks/clustering_association.ipynb` and run all.

If you edit `analysis.py` / `preprocessing.py` mid-session, re-run the import cell (it reloads modules) or restart the kernel.

---

## Good places to add next

- Extra shared features in `COMMON_MODEL_FEATURES` + the matching `clean_*` mapper
- New association concepts inside `association_table` (keep Wilson CIs / `diff(...)` rows so `compare_associations` / `effect_size_agreement` still work)
- Alternate clusterers or a silhouette sweep UI in the notebook
- Write-up of consistent vs mixed findings into the final report / slides
- More aggregate external checks via `prototype.ipynb` (already wired)
- Pairwise agreement involving HDHI on the overlapping concept subset only

---

## Findings from `clustering_association.ipynb` (first pass)

Numbers below come from a full run of the notebook on this branch. CSV / plot artifacts are under `notebooks/plots/clustering_association/`.

### Sample sizes and base 30-day rates

| Source | Rows | Patients | 30-day rate | `<30` | `>30` | `NO` |
|---|---:|---:|---:|---:|---:|---:|
| CMS SynPUF | 63,708 | 37,587 | **9.6%** | 6,089 | 20,364 | 37,255 |
| UCI Diabetes | 100,911 | 70,837 | **11.2%** | 11,314 | 35,295 | 54,302 |
| HDHI | 14,307 | 12,188 | **4.2%** | 605 | 1,514 | 12,188 |

Base rates differ by population — do not compare raw AUCs or rates as if the cohorts were exchangeable.

### Association directions (`compare_associations`)

| Concept | Verdict | SynPUF | UCI | HDHI |
|---|---|---|---|---|
| Heart failure | **consistent** | positive | positive | positive |
| Kidney disease | **consistent** | positive | positive | positive |
| Prior inpatient use | **consistent** | positive | positive | unavailable |
| Sex | **consistent** | near-zero | near-zero | near-zero |
| Age | mixed | near-zero | negative | positive |
| COPD | mixed | positive | near-zero | unavailable |

**Takeaway:** comorbidity burden (HF, kidney) and recent hospital use look like shared risk structure across sources. Sex is flat. Age and COPD do not travel cleanly.

### Prior inpatient gradient (SynPUF vs UCI)

Readmission rises with prior inpatient stays in both sources; the climb is steeper in UCI:

| Prior IP stays | SynPUF rate | UCI rate | Gap (pp) |
|---|---:|---:|---:|
| 0 | 8.5% | 8.5% | ~0 |
| 1 | 10.3% | 13.0% | +2.7 |
| 2 | 12.2% | 17.4% | +5.2 |
| 3+ | 14.6% | 25.7% | +11.2 |

Length of stay also trends upward with readmission in both (SynPUF ~8.6% at 0–2 days → ~10.7% at 8–14; UCI ~9.2% → ~13.4%).

### Clusters (k=4 within each source)

Cluster IDs are **not** aligned across datasets — compare profile shape, not ID numbers.

**CMS SynPUF** (silhouette ≈ 0.14)

| Cluster | n | Readmit | Profile sketch |
|---|---:|---:|---|
| 0 | 23,177 | **13.9%** | High HF/COPD/kidney/diabetes, longer LOS |
| 3 | 10,014 | **11.7%** | Highest prior IP/ER/OP utilization |
| 1 | 17,251 | 6.1% | Lower comorbidity / prior use |
| 2 | 13,266 | 4.8% | Lowest readmit; no diabetes flag |

**UCI Diabetes** (silhouette ≈ 0.20)

| Cluster | n | Readmit | Profile sketch |
|---|---:|---:|---|
| 3 | 3,982 | **15.7%** | Highest prior IP; all have kidney flag |
| 0 | 16,509 | **13.1%** | All HF; higher prior IP |
| 2 | 49,915 | 12.1% | No HF; more diagnoses / longer LOS |
| 1 | 30,505 | 8.1% | Younger, shorter stays, low comorbidity |

**HDHI** (silhouette ≈ 0.37; fewer features)

| Cluster | n | Readmit | Profile sketch |
|---|---:|---:|---|
| 0 | 1,419 | **6.3%** | All kidney; longer stays; some HF |
| 2 | 3,474 | **5.2%** | Almost all HF |
| 1 | 6,574 | 3.6% | No HF/kidney/diabetes |
| 3 | 2,840 | 3.5% | Diabetes only; no HF/kidney |

**Takeaway:** each source has a higher-readmit subgroup that looks “sicker” (more HF/kidney and/or more prior utilization), even though absolute rates and available features differ.

### Effect-size agreement (SynPUF ↔ UCI)

Signed rate differences (high−low) for shared concepts:

| Concept | SynPUF Δ | UCI Δ | Same direction? |
|---|---:|---:|---|
| Prior inpatient use | +0.061 | +0.172 | yes |
| Kidney | +0.070 | +0.047 | yes |
| Heart failure | +0.069 | +0.023 | yes |
| Sex | ~0 | ~0 | yes (near-zero) |
| Age | ~0 | −0.005 | no |
| COPD | +0.069 | ~0 | no |

**Summary metrics:** Spearman ρ ≈ **0.60** (n=6 concepts), **4/6** same direction, mean |Δ gap| ≈ 0.042. Magnitudes are not identical (UCI prior-IP effect is larger), but ranks/signs mostly agree.

### Label sensitivity (`<30` vs `NO` only)

Dropping `>30` shrinks samples (SynPUF 63,708 → 43,344; UCI 100,911 → 65,616; HDHI 14,307 → 12,793).

| Concept | Primary verdict | `<30` vs `NO` verdict | Stable? |
|---|---|---|---|
| Heart failure | consistent | consistent | yes |
| Kidney | consistent | consistent | yes |
| Prior inpatient use | consistent | consistent | yes |
| Age | mixed | mixed | yes |
| COPD | mixed | consistent | no |
| Sex | consistent | mixed | no |

HF / kidney / prior-IP stay consistent under the stricter negative class. Sex/COPD flip at the margin (near-zero thresholds), so treat those as weak.

### Cross-source cluster profile matching

Cosine similarity on standardized shared profile features (not cluster IDs):

| Pair | Notable match | Cosine | Readmit rates |
|---|---|---:|---|
| SynPUF → UCI | Syn 0 ↔ UCI 0 (high HF / sicker) | 0.07 | 13.9% ↔ 13.1% |
| SynPUF → UCI | Syn 1 ↔ UCI 1 (lower risk) | 0.30 | 6.1% ↔ 8.1% |
| UCI → HDHI | UCI 3 ↔ HDHI 0 (kidney-heavy) | 0.23 | 15.7% ↔ 6.3% |
| UCI → HDHI | UCI 0 ↔ HDHI 2 (HF-heavy) | 0.24 | 13.1% ↔ 5.2% |

Absolute rates differ (especially HDHI), but **high-comorbidity / high-utilization profiles** tend to map to higher-readmit clusters in the other source. Cosines are modest — treat as qualitative support, not identity of clusters.

### Possible answer for Research Question

Patient-level characteristics associated with 30-day readmission are **partly consistent** across SynPUF, UCI, and HDHI — especially heart failure, kidney disease, and prior inpatient use — while age and COPD are not. Effect-size ranks agree moderately (SynPUF↔UCI ρ≈0.6), and the main comorbidity/utilization findings survive a `<30` vs `NO` label sensitivity check. Cluster profiles suggest similar “sicker” subgroups across sources even when IDs and base rates differ. That supports shared risk structure without claiming the populations are interchangeable.
