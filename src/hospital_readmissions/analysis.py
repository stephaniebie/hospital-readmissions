"""EDA, associations, baselines, clustering, and cross-source comparison.

All modeling helpers fit on one source at a time. Cross-source functions compare
effect directions / profiles, never pooled rows.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from hospital_readmissions.preprocessing import (
    COMMON_MODEL_FEATURES,
    DatasetSpec,
)

IP_BINS = [-0.1, 0, 1, 2, 100]
IP_LABS = ["0", "1", "2", "3+"]
AGE_BINS = [17, 44, 64, 120]
AGE_LABS = ["18-44", "45-64", "65+"]
LOS_BINS = [-0.1, 2, 4, 7, 14]
LOS_LABS = ["0-2", "3-4", "5-7", "8-14"]


def audit_source(
    df: pd.DataFrame,
    source_name: str,
    *,
    patient_id: str | None = "patient_id",
    target: str | None = "readmitted_30d",
) -> pd.DataFrame:
    """One-row audit summary. Does not modify df."""
    n = len(df)
    n_patients = (
        int(df[patient_id].nunique())
        if patient_id and patient_id in df.columns
        else np.nan
    )
    miss = float(df.isna().mean().mean()) if n else np.nan
    rate = (
        float(df[target].mean())
        if target and target in df.columns
        else np.nan
    )
    multi = np.nan
    if patient_id and patient_id in df.columns and n:
        multi = float((df.groupby(patient_id).size() > 1).mean())
    return pd.DataFrame(
        [
            {
                "source": source_name,
                "rows": n,
                "patients": n_patients,
                "mean_missingness": round(miss, 4) if miss == miss else np.nan,
                "outcome_rate": round(rate, 4) if rate == rate else np.nan,
                "share_patients_with_repeat_rows": round(multi, 4)
                if multi == multi
                else np.nan,
                "columns": df.shape[1],
            }
        ]
    )


def rate_by_bin(
    df: pd.DataFrame,
    col: str,
    bins: list[float],
    labels: list[str],
    target: str = "readmitted_30d",
) -> pd.DataFrame:
    """Readmission rate by binned feature, with subgroup n."""
    band = pd.cut(df[col], bins=bins, labels=labels, include_lowest=True)
    out = (
        df.groupby(band, observed=True)[target]
        .agg(n="size", rate="mean")
        .reindex(labels)
    )
    out["rate_pct"] = (100 * out["rate"]).round(2)
    out.index.name = col
    return out


def eda_report(
    df: pd.DataFrame,
    spec: DatasetSpec | None = None,
) -> dict[str, Any]:
    """Compact tables for one encounter-level source.

    Skips rate tables when the underlying column is absent (e.g. HDHI has no
    prior-utilization fields).
    """
    spec = spec or DatasetSpec(name=str(df.get("source", pd.Series(["unknown"])).iloc[0]))
    target = spec.target
    audit = audit_source(df, spec.name, patient_id=spec.patient_id, target=target)
    tables: dict[str, Any] = {"audit": audit}
    for key, col, bins, labels in (
        ("prior_inpatient", "prior_inpatient_count", IP_BINS, IP_LABS),
        ("age", "age", AGE_BINS, AGE_LABS),
        ("length_of_stay", "length_of_stay_days", LOS_BINS, LOS_LABS),
    ):
        if col in df.columns:
            tables[key] = rate_by_bin(df, col, bins, labels, target)
    if "sex" in df.columns:
        sex = (
            df.groupby("sex", observed=True)[target]
            .agg(n="size", rate="mean")
        )
        sex["rate_pct"] = (100 * sex["rate"]).round(2)
        tables["sex"] = sex
    for flag in ("heart_failure", "copd", "kidney", "diabetes"):
        if flag in df.columns:
            g = df.groupby(flag, observed=True)[target].agg(n="size", rate="mean")
            g["rate_pct"] = (100 * g["rate"]).round(2)
            tables[flag] = g
    return tables


def _wilson_ci(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n <= 0:
        return (np.nan, np.nan)
    z = stats.norm.ppf(1 - alpha / 2)
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z / denom) * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return (max(0.0, center - half), min(1.0, center + half))


def association_table(
    df: pd.DataFrame,
    source_name: str,
    target: str = "readmitted_30d",
) -> pd.DataFrame:
    """Simple within-source associations with rate differences and CIs.

    Prefer these directions over comparing raw AUCs across populations.
    """
    rows: list[dict[str, Any]] = []
    base = float(df[target].mean())

    # Prior inpatient: 3+ vs 0
    if "prior_inpatient_count" in df.columns:
        low = df[df["prior_inpatient_count"] <= 0]
        high = df[df["prior_inpatient_count"] >= 3]
        for label, part in (("prior_ip=0", low), ("prior_ip>=3", high)):
            k, n = int(part[target].sum()), len(part)
            lo, hi = _wilson_ci(k, n)
            rows.append(
                {
                    "source": source_name,
                    "concept": "prior_inpatient_use",
                    "level": label,
                    "n": n,
                    "rate": k / n if n else np.nan,
                    "rate_ci_low": lo,
                    "rate_ci_high": hi,
                }
            )
        if len(low) and len(high):
            rows.append(
                {
                    "source": source_name,
                    "concept": "prior_inpatient_use",
                    "level": "diff(high-low)",
                    "n": len(low) + len(high),
                    "rate": float(high[target].mean() - low[target].mean()),
                    "rate_ci_low": np.nan,
                    "rate_ci_high": np.nan,
                }
            )

    # Age 65+ vs 18-44
    if "age" in df.columns:
        young = df[df["age"].between(18, 44)]
        older = df[df["age"] >= 65]
        for label, part in (("age_18-44", young), ("age_65+", older)):
            k, n = int(part[target].sum()), len(part)
            lo, hi = _wilson_ci(k, n)
            rows.append(
                {
                    "source": source_name,
                    "concept": "age",
                    "level": label,
                    "n": n,
                    "rate": k / n if n else np.nan,
                    "rate_ci_low": lo,
                    "rate_ci_high": hi,
                }
            )
        if len(young) and len(older):
            rows.append(
                {
                    "source": source_name,
                    "concept": "age",
                    "level": "diff(65+_minus_18-44)",
                    "n": len(young) + len(older),
                    "rate": float(older[target].mean() - young[target].mean()),
                    "rate_ci_low": np.nan,
                    "rate_ci_high": np.nan,
                }
            )

    # Sex
    if "sex" in df.columns:
        sex_parts: dict[str, pd.DataFrame] = {}
        for level, part in df.groupby("sex", observed=True):
            sex_parts[str(level)] = part
            k, n = int(part[target].sum()), len(part)
            lo, hi = _wilson_ci(k, n)
            rows.append(
                {
                    "source": source_name,
                    "concept": "sex",
                    "level": str(level),
                    "n": n,
                    "rate": k / n if n else np.nan,
                    "rate_ci_low": lo,
                    "rate_ci_high": hi,
                }
            )
        if "Female" in sex_parts and "Male" in sex_parts:
            female, male = sex_parts["Female"], sex_parts["Male"]
            rows.append(
                {
                    "source": source_name,
                    "concept": "sex",
                    "level": "diff(Male-Female)",
                    "n": len(female) + len(male),
                    "rate": float(male[target].mean() - female[target].mean()),
                    "rate_ci_low": np.nan,
                    "rate_ci_high": np.nan,
                }
            )

    # Binary clinical flags
    for flag in ("heart_failure", "copd", "kidney"):
        if flag not in df.columns:
            continue
        off = df[df[flag] == 0]
        on = df[df[flag] == 1]
        for label, part in ((f"{flag}=0", off), (f"{flag}=1", on)):
            k, n = int(part[target].sum()), len(part)
            lo, hi = _wilson_ci(k, n)
            rows.append(
                {
                    "source": source_name,
                    "concept": flag,
                    "level": label,
                    "n": n,
                    "rate": k / n if n else np.nan,
                    "rate_ci_low": lo,
                    "rate_ci_high": hi,
                }
            )
        if len(off) and len(on):
            rows.append(
                {
                    "source": source_name,
                    "concept": flag,
                    "level": "diff(1-0)",
                    "n": len(off) + len(on),
                    "rate": float(on[target].mean() - off[target].mean()),
                    "rate_ci_low": np.nan,
                    "rate_ci_high": np.nan,
                }
            )

    out = pd.DataFrame(rows)
    out["base_rate"] = base
    return out


def _build_preprocessor(features: list[str], X: pd.DataFrame) -> ColumnTransformer:
    num = [c for c in features if c != "sex" and c in X.columns]
    cat = [c for c in features if c == "sex" and c in X.columns]
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        ("sc", StandardScaler()),
                    ]
                ),
                num,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        (
                            "oh",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                cat,
            ),
        ]
    )


def fit_baselines(
    df: pd.DataFrame,
    spec: DatasetSpec | None = None,
    *,
    test_size: float = 0.2,
    random_state: int = 0,
) -> pd.DataFrame:
    """Logistic regression + shallow tree with patient-grouped split."""
    spec = spec or DatasetSpec(name="unknown")
    features = [c for c in spec.features if c in df.columns]
    y = df[spec.target].astype(int)
    groups = df[spec.patient_id]
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(splitter.split(df, y, groups=groups))
    X_train, X_test = df.iloc[train_idx][features], df.iloc[test_idx][features]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    pre = _build_preprocessor(features, X_train)
    models = {
        "logistic": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=random_state
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=50, class_weight="balanced", random_state=random_state
        ),
    }
    rows = []
    prevalence = float(y_test.mean())
    for name, clf in models.items():
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        rows.append(
            {
                "source": spec.name,
                "model": name,
                "n_train": len(X_train),
                "n_test": len(X_test),
                "prevalence": round(prevalence, 4),
                "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
                "average_precision": round(
                    float(average_precision_score(y_test, proba)), 4
                ),
                "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
                "precision": round(
                    float(precision_score(y_test, pred, zero_division=0)), 4
                ),
                "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
            }
        )
    return pd.DataFrame(rows)


def cluster_profiles(
    df: pd.DataFrame,
    spec: DatasetSpec | None = None,
    *,
    k: int | None = None,
    ks: range = range(2, 6),
    sample: int = 10_000,
    random_state: int = 0,
) -> dict[str, Any]:
    """Cluster within one source; profile readmission after labels are assigned."""
    spec = spec or DatasetSpec(name="unknown")
    feat = [
        c
        for c in (
            "age",
            "length_of_stay_days",
            "prior_inpatient_count",
            "prior_er_count",
            "prior_outpatient_count",
            "diagnosis_count",
            "heart_failure",
            "copd",
            "kidney",
            "diabetes",
        )
        if c in df.columns
    ]
    X = df[feat].astype(float)
    # Choose k and report silhouette on a sample (full-data silhouette is too slow).
    samp_idx = X.sample(min(sample, len(X)), random_state=random_state).index
    Xs = StandardScaler().fit_transform(
        SimpleImputer(strategy="median").fit_transform(X.loc[samp_idx])
    )
    sil_by_k = {
        kk: float(
            silhouette_score(
                Xs,
                KMeans(n_clusters=kk, n_init=5, random_state=random_state).fit_predict(Xs),
            )
        )
        for kk in ks
    }
    best = max(sil_by_k, key=sil_by_k.get)
    if k is None:
        k = 4 if sil_by_k.get(4, -1) >= max(sil_by_k.values()) - 0.02 else best

    pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("km", KMeans(n_clusters=k, n_init=5, random_state=random_state)),
        ]
    )
    labels = pipe.fit_predict(X)
    Xt_s = pipe.named_steps["sc"].transform(
        pipe.named_steps["imp"].transform(X.loc[samp_idx])
    )
    sil = float(silhouette_score(Xt_s, labels[X.index.get_indexer(samp_idx)]))
    tagged = df.copy()
    tagged["cluster"] = labels
    prof = (
        tagged.groupby("cluster")
        .agg(
            n=(spec.target, "size"),
            readmit_rate=(spec.target, "mean"),
            **{c: (c, "mean") for c in feat},
        )
        .round(3)
    )
    return {
        "source": spec.name,
        "k": k,
        "silhouette": sil,
        "silhouette_by_k": sil_by_k,
        "profiles": prof,
        "labels": labels,
        "features": feat,
        "spec": asdict(spec),
    }


def compare_associations(assoc_by_source: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mark each concept consistent / mixed / unavailable across sources.

    Uses the signed rate-difference rows (levels starting with 'diff').
    """
    concepts = sorted(
        {
            r
            for df in assoc_by_source.values()
            for r in df["concept"].unique()
        }
    )
    rows = []
    for concept in concepts:
        dirs: dict[str, str] = {}
        for source, df in assoc_by_source.items():
            part = df[(df["concept"] == concept) & df["level"].astype(str).str.startswith("diff")]
            if part.empty:
                dirs[source] = "unavailable"
                continue
            delta = float(part.iloc[0]["rate"])
            if abs(delta) < 0.005:
                dirs[source] = "near_zero"
            elif delta > 0:
                dirs[source] = "positive"
            else:
                dirs[source] = "negative"
        present = [d for d in dirs.values() if d not in ("unavailable",)]
        if len(present) < 2:
            verdict = "unavailable"
        elif len(set(present)) == 1:
            verdict = "consistent"
        elif "near_zero" in present and len(set(present) - {"near_zero"}) <= 1:
            verdict = "mixed"
        else:
            verdict = "mixed"
        row = {"concept": concept, "interpretation": verdict}
        row.update({f"{s}_direction": dirs.get(s, "unavailable") for s in assoc_by_source})
        rows.append(row)
    return pd.DataFrame(rows)


def compare_pattern_rates(
    frames: dict[str, pd.DataFrame],
    patterns: dict[str, tuple[list[float], list[str]]] | None = None,
    target: str = "readmitted_30d",
) -> pd.DataFrame:
    """Side-by-side rate tables for shared bins (direction comparison aid)."""
    patterns = patterns or {
        "prior_inpatient_count": (IP_BINS, IP_LABS),
        "age": (AGE_BINS, AGE_LABS),
        "length_of_stay_days": (LOS_BINS, LOS_LABS),
    }
    rows = []
    for col, (bins, labels) in patterns.items():
        tables = {}
        for name, df in frames.items():
            if col not in df.columns:
                continue
            tables[name] = rate_by_bin(df, col, bins, labels, target)
        if len(tables) < 2:
            continue
        names = list(tables)
        for lab in labels:
            row = {"pattern": col, "bin": lab}
            for name in names:
                t = tables[name]
                if lab in t.index:
                    row[f"{name}_n"] = int(t.loc[lab, "n"]) if pd.notna(t.loc[lab, "n"]) else 0
                    row[f"{name}_rate"] = float(t.loc[lab, "rate"]) if pd.notna(t.loc[lab, "rate"]) else np.nan
                else:
                    row[f"{name}_n"] = 0
                    row[f"{name}_rate"] = np.nan
            if len(names) == 2:
                a, b = names
                if pd.notna(row.get(f"{a}_rate")) and pd.notna(row.get(f"{b}_rate")):
                    row["rate_gap_pp"] = round(
                        100 * (row[f"{b}_rate"] - row[f"{a}_rate"]), 2
                    )
            rows.append(row)
    return pd.DataFrame(rows)


def effect_size_table(assoc_by_source: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Wide table of signed rate differences (``diff(...)`` rows) by concept × source."""
    rows: list[dict[str, Any]] = []
    concepts = sorted(
        {c for df in assoc_by_source.values() for c in df["concept"].unique()}
    )
    for concept in concepts:
        row: dict[str, Any] = {"concept": concept}
        for source, df in assoc_by_source.items():
            part = df[
                (df["concept"] == concept)
                & df["level"].astype(str).str.startswith("diff")
            ]
            row[source] = float(part.iloc[0]["rate"]) if len(part) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _direction_from_delta(delta: float, near_zero: float = 0.005) -> str:
    if delta != delta:  # NaN
        return "unavailable"
    if abs(delta) < near_zero:
        return "near_zero"
    return "positive" if delta > 0 else "negative"


def effect_size_agreement(
    assoc_by_source: dict[str, pd.DataFrame],
    source_a: str,
    source_b: str,
    *,
    near_zero: float = 0.005,
) -> dict[str, Any]:
    """Quantify consistency of association effect sizes between two sources.

    Returns Spearman correlation of signed rate differences, share of concepts
    with the same direction label, and mean absolute gap in effect sizes.
    Concepts missing in either source are excluded from the correlation.
    """
    wide = effect_size_table(assoc_by_source)
    if source_a not in wide.columns or source_b not in wide.columns:
        raise KeyError(f"Need both {source_a!r} and {source_b!r} in association tables")

    paired = wide[["concept", source_a, source_b]].dropna()
    detail_rows = []
    for _, r in paired.iterrows():
        a, b = float(r[source_a]), float(r[source_b])
        da, db = _direction_from_delta(a, near_zero), _direction_from_delta(b, near_zero)
        detail_rows.append(
            {
                "concept": r["concept"],
                f"{source_a}_effect": a,
                f"{source_b}_effect": b,
                "abs_gap": abs(a - b),
                f"{source_a}_direction": da,
                f"{source_b}_direction": db,
                "same_direction": da == db,
            }
        )
    detail = pd.DataFrame(detail_rows)
    if detail.empty:
        return {
            "source_a": source_a,
            "source_b": source_b,
            "n_concepts": 0,
            "spearman_rho": np.nan,
            "spearman_pvalue": np.nan,
            "share_same_direction": np.nan,
            "mean_abs_gap": np.nan,
            "detail": detail,
        }

    rho, pval = stats.spearmanr(detail[f"{source_a}_effect"], detail[f"{source_b}_effect"])
    return {
        "source_a": source_a,
        "source_b": source_b,
        "n_concepts": int(len(detail)),
        "spearman_rho": float(rho) if rho == rho else np.nan,
        "spearman_pvalue": float(pval) if pval == pval else np.nan,
        "share_same_direction": float(detail["same_direction"].mean()),
        "mean_abs_gap": float(detail["abs_gap"].mean()),
        "detail": detail,
    }


def restrict_readmitted_labels(
    df: pd.DataFrame,
    *,
    keep: tuple[str, ...] = ("<30", "NO"),
    label_col: str = "readmitted",
    target: str = "readmitted_30d",
) -> pd.DataFrame:
    """Keep selected ``readmitted`` categories (default: ``<30`` vs ``NO``, drop ``>30``)."""
    if label_col not in df.columns:
        raise KeyError(f"{label_col!r} required for label sensitivity")
    labels = df[label_col].astype(str)
    out = df.loc[labels.isin(keep)].copy()
    out[target] = labels.loc[out.index].eq("<30").astype(int)
    return out.reset_index(drop=True)


def association_label_sensitivity(
    frames: dict[str, pd.DataFrame],
    *,
    keep: tuple[str, ...] = ("<30", "NO"),
    label_col: str = "readmitted",
    target: str = "readmitted_30d",
) -> dict[str, Any]:
    """Compare associations under the primary label vs ``<30`` vs ``NO`` only.

    Primary = whatever ``readmitted_30d`` already encodes (usually ``<30`` vs
    ``>30``+``NO``). Sensitivity drops later readmissions so negatives are only
    never-readmitted stays.
    """
    primary_assoc = {
        name: association_table(df, name, target=target) for name, df in frames.items()
    }
    sens_frames = {
        name: restrict_readmitted_labels(
            df, keep=keep, label_col=label_col, target=target
        )
        for name, df in frames.items()
    }
    sens_assoc = {
        name: association_table(df, name, target=target)
        for name, df in sens_frames.items()
    }

    primary_verdicts = compare_associations(primary_assoc)
    sens_verdicts = compare_associations(sens_assoc)
    merged = primary_verdicts.merge(
        sens_verdicts,
        on="concept",
        suffixes=("_primary", "_lt30_vs_no"),
    )
    merged["verdict_stable"] = (
        merged["interpretation_primary"] == merged["interpretation_lt30_vs_no"]
    )

    return {
        "keep_labels": list(keep),
        "n_rows": {
            name: {"primary": len(frames[name]), "lt30_vs_no": len(sens_frames[name])}
            for name in frames
        },
        "primary_assoc": primary_assoc,
        "sens_assoc": sens_assoc,
        "primary_verdicts": primary_verdicts,
        "sens_verdicts": sens_verdicts,
        "verdict_stability": merged,
        "primary_effects": effect_size_table(primary_assoc),
        "sens_effects": effect_size_table(sens_assoc),
        "sens_frames": sens_frames,
    }


def match_cluster_profiles(
    cluster_results: dict[str, dict[str, Any]],
    *,
    min_shared_features: int = 3,
) -> dict[str, Any]:
    """Match clusters across sources by cosine similarity of standardized profiles.

    Cluster IDs are not aligned a priori. For each ordered pair of sources, each
    cluster in A is matched to its highest-similarity cluster in B on the
    intersection of numeric profile features (excluding ``n`` / ``readmit_rate``).
    """
    sources = list(cluster_results)
    meta_cols = {"n", "readmit_rate"}
    pair_sims: dict[str, pd.DataFrame] = {}
    match_rows: list[dict[str, Any]] = []

    for i, src_a in enumerate(sources):
        for src_b in sources[i + 1 :]:
            prof_a = cluster_results[src_a]["profiles"].copy()
            prof_b = cluster_results[src_b]["profiles"].copy()
            feat = [
                c
                for c in prof_a.columns
                if c in prof_b.columns and c not in meta_cols
            ]
            if len(feat) < min_shared_features:
                continue

            xa = prof_a[feat].astype(float).to_numpy()
            xb = prof_b[feat].astype(float).to_numpy()
            # Standardize on the pooled cluster centers so scale doesn't dominate.
            scaler = StandardScaler()
            scaler.fit(np.vstack([xa, xb]))
            sim = cosine_similarity(scaler.transform(xa), scaler.transform(xb))
            sim_df = pd.DataFrame(
                sim,
                index=[f"{src_a}:{int(c)}" for c in prof_a.index],
                columns=[f"{src_b}:{int(c)}" for c in prof_b.index],
            )
            pair_key = f"{src_a}__{src_b}"
            pair_sims[pair_key] = sim_df

            for ai, ca in enumerate(prof_a.index):
                bj = int(np.argmax(sim[ai]))
                cb = prof_b.index[bj]
                match_rows.append(
                    {
                        "source_a": src_a,
                        "cluster_a": int(ca),
                        "source_b": src_b,
                        "cluster_b": int(cb),
                        "cosine_similarity": float(sim[ai, bj]),
                        "shared_features": ",".join(feat),
                        "n_shared_features": len(feat),
                        "readmit_a": float(prof_a.loc[ca, "readmit_rate"]),
                        "readmit_b": float(prof_b.loc[cb, "readmit_rate"]),
                        "n_a": int(prof_a.loc[ca, "n"]),
                        "n_b": int(prof_b.loc[cb, "n"]),
                        "abs_readmit_gap": abs(
                            float(prof_a.loc[ca, "readmit_rate"])
                            - float(prof_b.loc[cb, "readmit_rate"])
                        ),
                    }
                )

    matches = pd.DataFrame(match_rows)
    if not matches.empty:
        matches = matches.sort_values(
            ["source_a", "source_b", "cosine_similarity"], ascending=[True, True, False]
        ).reset_index(drop=True)

    return {
        "similarity_matrices": pair_sims,
        "matches": matches,
        "sources": sources,
    }


def summarize_aggregate_benchmarks(
    syn_rate: float,
    cms_hospital: pd.DataFrame,
    california: pd.DataFrame,
    hrrp: pd.DataFrame,
) -> dict[str, Any]:
    """High-level aggregate checks (not patient-level associations)."""
    out: dict[str, Any] = {"syn_overall_rate_pct": round(100 * syn_rate, 2)}

    # Prefer hospital-wide measure if present
    scores = cms_hospital.dropna(subset=["score"])
    hwr_ids = [
        m
        for m in scores["Measure ID"].unique()
        if "HOSP_WIDE" in str(m) or "HWR" in str(m)
    ]
    if hwr_ids:
        hwr = scores[scores["Measure ID"] == hwr_ids[0]]
        out["cms_hwr_measure"] = hwr_ids[0]
        out["cms_hwr_mean"] = round(float(hwr["score"].mean()), 2)
        out["cms_hwr_n_facilities"] = int(hwr["Facility ID"].nunique())
    else:
        out["cms_hwr_measure"] = None
        out["cms_hwr_mean"] = round(float(scores["score"].mean()), 2) if len(scores) else np.nan

    latest = int(california["Year"].max()) if len(california) else None
    if latest is not None:
        ca_latest = california[california["Year"] == latest]
        overall = ca_latest[
            ca_latest["Strata Name"].astype(str).str.casefold().isin(["overall", "all"])
        ]
        out["ca_latest_year"] = latest
        out["ca_overall_rate_pct"] = (
            round(float(overall["rate_pct"].iloc[0]), 2) if len(overall) else np.nan
        )
        age = ca_latest[ca_latest["Strata"] == "Age"][
            ["Strata Name", "rate_pct"]
        ].set_index("Strata Name")
        out["ca_age_strata"] = age["rate_pct"].round(2).to_dict()

    err_col = next((c for c in hrrp.columns if "Excess Readmission" in c), None)
    if err_col:
        err = pd.to_numeric(hrrp[err_col], errors="coerce")
        out["hrrp_err_mean"] = round(float(err.mean()), 3)
        out["hrrp_share_above_1"] = round(float((err > 1).mean()), 3)
    return out


# Silence unused import warning for COMMON_MODEL_FEATURES re-export convenience
__all__ = [
    "COMMON_MODEL_FEATURES",
    "DatasetSpec",
    "association_label_sensitivity",
    "association_table",
    "audit_source",
    "cluster_profiles",
    "compare_associations",
    "compare_pattern_rates",
    "eda_report",
    "effect_size_agreement",
    "effect_size_table",
    "fit_baselines",
    "match_cluster_profiles",
    "rate_by_bin",
    "restrict_readmitted_labels",
    "summarize_aggregate_benchmarks",
]
