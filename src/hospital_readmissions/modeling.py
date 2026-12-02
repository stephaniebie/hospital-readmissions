"""Decision tree vs. random forest for 30-day readmission: tuning, thresholds, evaluation, efficiency.

Used by ``notebooks/model_tuning.ipynb`` (CMS SynPUF) and ``notebooks/model_tuning_uci.ipynb``
(UCI Diabetes 130-US Hospitals). Both tables use the same target and patient-id column names
(``data.TARGET`` / ``data.GROUP``), so every helper works on either. Every function respects the two
rules that keep the numbers honest:

* **Group by patient.** One patient can have several stays, so all cross-validation uses
  ``StratifiedGroupKFold`` on ``patient_id`` (a row-level split would let the model recognise a
  patient it has already seen). The test set comes from ``data.patient_split``.
* **Learn only from training rows.** Encoding, resampling and the decision threshold are fitted
  inside the training folds; the test set is touched once, at the end.

Trees need no scaling, and scikit-learn trees handle the missing
``chronic_condition_count_prior_year`` values natively, so preprocessing is just one-hot
encoding of the categorical (non-numeric) columns: ``sex`` and ``race`` on SynPUF, the
admission / discharge / diagnosis groups and medication columns on UCI.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from hospital_readmissions.data import GROUP, TARGET

RANDOM_STATE = 0
SCORING = {"roc_auc": "roc_auc", "average_precision": "average_precision"}


# --------------------------------------------------------------------------- building models

def make_preprocessor(features: list[str] | None = None) -> ColumnTransformer:
    """One-hot encode every non-numeric column, pass the rest through. ``features`` is kept for API symmetry."""
    cats = make_column_selector(dtype_include=["object", "category", "string"])
    return ColumnTransformer(
        [("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats)],
        remainder="passthrough", verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def make_pipeline(estimator, features: list[str]) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(features)), ("model", estimator)])


def make_tree(features, **params) -> Pipeline:
    return make_pipeline(DecisionTreeClassifier(random_state=RANDOM_STATE, **params), features)


def make_forest(features, **params) -> Pipeline:
    params.setdefault("n_jobs", -1)
    return make_pipeline(RandomForestClassifier(random_state=RANDOM_STATE, **params), features)


class Resampled(BaseEstimator, ClassifierMixin):
    """Fit ``estimator`` on a randomly under- or over-sampled copy of the training data.

    Because resampling happens inside ``fit``, cross-validation resamples only the training
    folds, never the fold being scored (resampling before the split would leak duplicates of
    test rows into training).
    """

    def __init__(self, estimator=None, strategy: str = "under", ratio: float = 1.0, random_state: int = RANDOM_STATE):
        self.estimator = estimator
        self.strategy = strategy
        self.ratio = ratio            # minority : majority after resampling
        self.random_state = random_state

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        y = np.asarray(y)
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        if self.strategy == "under":
            neg = rng.choice(neg, size=min(len(neg), int(round(len(pos) / self.ratio))), replace=False)
        elif self.strategy == "over":
            pos = np.concatenate([pos, rng.choice(pos, size=max(0, int(round(len(neg) * self.ratio)) - len(pos)))])
        else:
            raise ValueError(f"unknown strategy {self.strategy!r}")
        idx = rng.permutation(np.concatenate([pos, neg]))
        Xr = X.iloc[idx] if hasattr(X, "iloc") else X[idx]
        self.estimator_ = clone(self.estimator).fit(Xr, y[idx])
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)

    @property
    def feature_importances_(self):
        return self.estimator_.feature_importances_


# --------------------------------------------------------------------------- cross-validation

def grouped_cv(n_splits: int = 5) -> StratifiedGroupKFold:
    """Folds that keep each patient in one fold and keep the positive rate (~10%) the same in every fold."""
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def xy(df: pd.DataFrame, features: list[str]):
    return df[features], df[TARGET].to_numpy(), df[GROUP].to_numpy()


def tune(pipe: Pipeline, param_grid: dict, train: pd.DataFrame, features: list[str],
         n_iter: int | None = None, refit: str = "roc_auc", n_splits: int = 5):
    """Grid search (``n_iter=None``) or random search over ``param_grid`` with grouped CV on train only.

    Hyperparameters are chosen on ROC-AUC because it does not depend on a threshold; the
    threshold is chosen separately (``choose_threshold``). Average precision is recorded too.
    """
    X, y, g = xy(train, features)
    common = dict(scoring=SCORING, refit=refit, cv=grouped_cv(n_splits), return_train_score=True, n_jobs=1)
    if n_iter is None:
        search = GridSearchCV(pipe, param_grid, **common)
    else:
        search = RandomizedSearchCV(pipe, param_grid, n_iter=n_iter, random_state=RANDOM_STATE, **common)
    t = time.perf_counter()
    search.fit(X, y, groups=g)
    search.search_seconds_ = time.perf_counter() - t
    return search


def cv_results_table(search, top: int | None = 10) -> pd.DataFrame:
    res = pd.DataFrame(search.cv_results_)
    cols = [c for c in res.columns if c.startswith("param_")]
    out = res[cols + ["mean_test_roc_auc", "std_test_roc_auc", "mean_train_roc_auc",
                      "mean_test_average_precision", "mean_fit_time"]].copy()
    out.columns = [c.replace("param_model__", "").replace("param_", "") for c in out.columns]
    out = out.sort_values("mean_test_roc_auc", ascending=False).reset_index(drop=True)
    return out.head(top) if top else out


def oof_scores(pipe: Pipeline, train: pd.DataFrame, features: list[str], n_splits: int = 5) -> np.ndarray:
    """Out-of-fold predicted probabilities on the training set (each row scored by a model that never saw its patient)."""
    X, y, g = xy(train, features)
    return cross_val_predict(pipe, X, y, groups=g, cv=grouped_cv(n_splits), method="predict_proba")[:, 1]


def cv_summary(pipe: Pipeline, train: pd.DataFrame, features: list[str], n_splits: int = 5) -> dict:
    """Grouped-CV ROC-AUC / AP of one configuration (mean and std over folds) plus mean fit time."""
    X, y, g = xy(train, features)
    aucs, aps, fits = [], [], []
    for tr_idx, va_idx in grouped_cv(n_splits).split(X, y, g):
        m = clone(pipe)
        t = time.perf_counter()
        m.fit(X.iloc[tr_idx], y[tr_idx])
        fits.append(time.perf_counter() - t)
        p = m.predict_proba(X.iloc[va_idx])[:, 1]
        aucs.append(roc_auc_score(y[va_idx], p))
        aps.append(average_precision_score(y[va_idx], p))
    return {"cv_roc_auc": np.mean(aucs), "cv_roc_auc_std": np.std(aucs),
            "cv_avg_precision": np.mean(aps), "cv_fit_seconds": np.mean(fits)}


# --------------------------------------------------------------------------- thresholds + metrics

def choose_threshold(y_true, scores, rule: str = "f1", min_recall: float = 0.7) -> float:
    """Pick a probability cut-off on out-of-fold training scores.

    ``rule="f1"`` maximises F1; ``rule="recall"`` takes the highest threshold that still reaches
    ``min_recall`` (a hospital that wants to catch most readmissions and can afford more follow-ups).
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision, recall = precision[:-1], recall[:-1]
    if rule == "f1":
        f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
        return float(thresholds[np.nanargmax(f1)])
    if rule == "recall":
        ok = np.flatnonzero(recall >= min_recall)
        return float(thresholds[ok[-1]])
    raise ValueError(rule)


def metrics_at(y_true, scores, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y_true, scores),
        "avg_precision": average_precision_score(y_true, scores),
        "threshold": threshold,
        "f1": f1_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "accuracy": (tp + tn) / len(y_true),
        "flagged_share": pred.mean(),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


@dataclass
class Result:
    """A fitted model plus everything the final comparison table needs."""
    name: str
    features: list[str]
    pipe: Pipeline
    threshold: float
    test_scores: np.ndarray
    metrics: dict = field(default_factory=dict)


def fit_and_evaluate(name: str, pipe: Pipeline, train: pd.DataFrame, test: pd.DataFrame, features: list[str],
                     threshold_rule: str = "f1") -> Result:
    """Choose the threshold on out-of-fold train scores, refit on all of train, score the test set once."""
    oof = oof_scores(pipe, train, features)
    thr = choose_threshold(train[TARGET].to_numpy(), oof, rule=threshold_rule)
    X, y, _ = xy(train, features)
    model = clone(pipe)
    t = time.perf_counter()
    model.fit(X, y)
    fit_s = time.perf_counter() - t
    t = time.perf_counter()
    scores = model.predict_proba(test[features])[:, 1]
    pred_s = time.perf_counter() - t
    m = metrics_at(test[TARGET].to_numpy(), scores, thr)
    m.update(fit_seconds=fit_s, predict_seconds=pred_s, n_features=len(features))
    return Result(name, features, model, thr, scores, m)


def comparison_table(results: list[Result]) -> pd.DataFrame:
    cols = ["roc_auc", "avg_precision", "f1", "precision", "recall", "specificity", "accuracy",
            "threshold", "flagged_share", "fit_seconds", "predict_seconds", "n_features"]
    return pd.DataFrame({r.name: r.metrics for r in results}).T[cols]


def feature_names(pipe: Pipeline) -> list[str]:
    return list(pipe.named_steps["prep"].get_feature_names_out())


def impurity_importance(pipe: Pipeline) -> pd.Series:
    model = pipe.named_steps["model"]
    return pd.Series(model.feature_importances_, index=feature_names(pipe)).sort_values(ascending=False)


def permutation_importance_table(pipe: Pipeline, test: pd.DataFrame, features: list[str], n_repeats: int = 5) -> pd.DataFrame:
    """Drop in test ROC-AUC when one input column is shuffled (works on raw columns, so sex/race stay whole)."""
    from sklearn.inspection import permutation_importance
    r = permutation_importance(pipe, test[features], test[TARGET], scoring="roc_auc",
                               n_repeats=n_repeats, random_state=RANDOM_STATE, n_jobs=1)
    return (pd.DataFrame({"auc_drop": r.importances_mean, "std": r.importances_std}, index=features)
              .sort_values("auc_drop", ascending=False))


# --------------------------------------------------------------------------- efficiency + label window

def fit_time_curve(pipes: dict[str, Pipeline], train: pd.DataFrame, features: list[str],
                   fractions=(0.1, 0.25, 0.5, 1.0), repeats: int = 3) -> pd.DataFrame:
    """Median fit and predict time vs. number of training stays (scalability)."""
    rows = []
    X, y, _ = xy(train, features)
    rng = np.random.default_rng(RANDOM_STATE)
    for frac in fractions:
        n = int(len(X) * frac)
        idx = rng.choice(len(X), size=n, replace=False)
        for name, pipe in pipes.items():
            fits, preds = [], []
            for _ in range(repeats):
                m = clone(pipe)
                t = time.perf_counter(); m.fit(X.iloc[idx], y[idx]); fits.append(time.perf_counter() - t)
                t = time.perf_counter(); m.predict_proba(X); preds.append(time.perf_counter() - t)
            rows.append({"model": name, "train_stays": n, "fit_seconds": np.median(fits),
                         "predict_seconds_per_10k": np.median(preds) / len(X) * 1e4})
    return pd.DataFrame(rows)


def relabel_window(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """SynPUF only: label readmission within ``days`` of discharge instead of 30.

    Stays discharged less than ``days`` before the end of the data (2010-12-31) are dropped
    because their follow-up is incomplete. The death-based exclusions were made for the 30-day
    window, so for longer windows a few patients who died between day 31 and ``days`` stay in as 0s.
    """
    from hospital_readmissions.synpuf import STUDY_END
    out = df[df["discharge_date"] <= STUDY_END - pd.Timedelta(days=days)].copy()
    out[TARGET] = (out["days_to_next_admission"] <= days).astype("int8")
    return out


# --------------------------------------------------------------------------- saving results

def save_table(df: pd.DataFrame, dataset: str, name: str) -> Path:
    """Write a results table to ``results/model_tuning/<dataset>_<name>.csv`` (committed, for the code zip)."""
    out = Path(__file__).resolve().parents[2] / "results" / "model_tuning"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{dataset}_{name}.csv"
    df.to_csv(path)
    return path


def quick_grid(grid: dict, n: int = 2) -> dict:
    """First ``n`` values of every hyperparameter: a tiny grid for smoke-testing a notebook (MODEL_QUICK=1)."""
    return {k: list(v)[:n] for k, v in grid.items()}
