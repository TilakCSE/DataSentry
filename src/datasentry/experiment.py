"""Paired held-out comparisons of training-data cleaning strategies.

The public entry point accepts a DataFrame and returns one auditable result row
for every split, corruption condition, cleaning strategy, and estimator.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
import time
import unicodedata
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline

from .corruption import corrupt_training_features
from .preprocessing import build_preprocessor, select_strategy


@dataclass(frozen=True)
class ExperimentConfig:
    """Frozen parameters for a supervised tabular comparison.

    Defaults are short enough for a local demo. The paper runner supplies the
    prespecified five seeds and full factor grid explicitly.
    """

    seeds: tuple[int, ...] = (11,)
    levels: tuple[float, ...] = (0.0, 0.15, 0.30)
    mechanisms: tuple[str, ...] = ("mcar", "extreme")
    strategies: tuple[str, ...] = ("median", "knn", "iqr", "adaptive")
    models: tuple[str, ...] | None = None
    task: str = "regression"
    ordinal_target: bool = False
    test_size: float = 0.2
    drop_columns: tuple[str, ...] = ()
    categorical_columns: tuple[str, ...] = ()
    forest_estimators: int = 100
    mlp_max_iter: int = 250


def _models(config: ExperimentConfig) -> tuple[str, ...]:
    return config.models if config.models is not None else (
        ("ridge", "forest", "mlp") if config.task == "regression"
        else ("logistic", "forest", "mlp")
    )


def _validate(frame: pd.DataFrame, target: str, config: ExperimentConfig) -> None:
    if config.task not in {"regression", "classification"}:
        raise ValueError("task must be regression or classification")
    if config.ordinal_target and config.task != "classification":
        raise ValueError("ordinal_target is available only for classification")
    if target not in frame.columns:
        raise ValueError(f"Target column not found: {target}")
    if target in config.drop_columns:
        raise ValueError("Target cannot appear in drop_columns")
    if not 0 < config.test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if len(frame) < 10:
        raise ValueError("At least 10 rows are required")
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate column names are unsupported")
    missing = set(config.drop_columns) - set(frame.columns)
    if missing:
        raise ValueError(f"drop_columns not found: {sorted(missing)}")
    if frame.drop(columns=[target, *config.drop_columns]).shape[1] < 1:
        raise ValueError("At least one feature column is required")
    categorical = set(config.categorical_columns)
    if categorical - set(frame.columns):
        raise ValueError(f"categorical_columns not found: {sorted(categorical - set(frame.columns))}")
    if categorical.intersection({target, *config.drop_columns}):
        raise ValueError("Categorical feature overrides cannot include the target or dropped columns")
    if config.task == "regression":
        numeric_target = pd.to_numeric(frame[target], errors="coerce")
        if numeric_target.isna().any() or not np.isfinite(numeric_target.to_numpy(dtype=float)).all():
            raise ValueError("Regression target must contain finite numeric values only")
        if numeric_target.nunique() < 2:
            raise ValueError("Regression target must contain at least two distinct values")
    else:
        labels = frame[target]
        if labels.isna().any() or labels.map(lambda value: isinstance(value, str) and not value.strip()).any():
            raise ValueError("Classification target must not contain missing or blank labels")
        if pd.api.types.is_numeric_dtype(labels) and not np.isfinite(labels.to_numpy(dtype=float)).all():
            raise ValueError("Classification target must contain finite labels")
        if not pd.api.types.is_numeric_dtype(labels) and labels.map(type).nunique() > 1:
            raise ValueError("Classification labels must have one consistent type")
        if config.ordinal_target and not pd.api.types.is_numeric_dtype(labels):
            raise ValueError("Ordinal class-distance MAE requires numeric class labels")
        if labels.nunique() < 2:
            raise ValueError("Classification requires at least two target classes")
    if not config.seeds or not config.levels or not config.mechanisms or not config.strategies or not _models(config):
        raise ValueError("Experiment factors cannot be empty")
    if any(level < 0 or level > 1 for level in config.levels):
        raise ValueError("Corruption levels must be between 0 and 1")
    for values, supported, label in [
        (config.mechanisms, {"mcar", "mar", "extreme"}, "mechanism"),
        (config.strategies, {"median", "knn", "iqr", "adaptive", "validated", "dedup", "normalize"}, "strategy"),
        (_models(config), {"dummy", "ridge", "forest", "mlp"} if config.task == "regression"
         else {"dummy", "logistic", "forest", "mlp"}, "model"),
    ]:
        bad = set(values) - supported
        if bad:
            raise ValueError(f"Unsupported {label}: {sorted(bad)}")
    if config.forest_estimators < 1 or config.mlp_max_iter < 1:
        raise ValueError("Model iteration counts must be positive")


def make_group_split(features: pd.DataFrame, target: pd.Series, seed: int,
                     test_size: float) -> tuple[np.ndarray, np.ndarray]:
    """Split identical feature rows as indivisible groups."""
    groups = features.groupby(list(features.columns), dropna=False, sort=False).ngroup().to_numpy()
    if len(np.unique(groups)) < 2:
        raise ValueError("At least two distinct feature rows are required")
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=test_size,
                                         random_state=seed).split(features, target, groups))
    if len(train) < 2 or len(test) < 2:
        raise ValueError("Train and test partitions must each contain at least two rows")
    assert not set(groups[train]).intersection(groups[test])
    return train, test


def make_group_stratified_split(features: pd.DataFrame, target: pd.Series,
                                seed: int, test_size: float) -> tuple[np.ndarray, np.ndarray]:
    """Keep duplicate predictors together while representing every class.

    Group stratification is approximate when group sizes differ. Select the
    available fold closest to the requested test fraction and class mix.
    """
    groups = features.groupby(list(features.columns), dropna=False, sort=False).ngroup().to_numpy()
    class_counts = target.value_counts(dropna=False)
    folds = max(2, round(1 / test_size))
    unique_groups_per_class = pd.DataFrame({"label": target.to_numpy(), "group": groups}).groupby("label")["group"].nunique()
    if (unique_groups_per_class < folds).any():
        raise ValueError(f"Classification needs at least {folds} distinct feature groups per class "
                         "for this held-out split; reduce the test fraction or collect more examples")
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    candidates = []
    expected = class_counts / len(target)
    for train, test in splitter.split(features, target, groups):
        train_counts = target.iloc[train].value_counts()
        test_counts = target.iloc[test].value_counts()
        if not set(class_counts.index).issubset(train_counts.index) or not set(class_counts.index).issubset(test_counts.index):
            continue
        class_distance = (test_counts.reindex(class_counts.index, fill_value=0) / len(test) - expected).abs().sum()
        size_distance = abs(len(test) / len(target) - test_size)
        candidates.append((float(class_distance + size_distance), train, test))
    if not candidates:
        raise ValueError("No grouped held-out split represents every class; use more data or fewer classes")
    _, train, test = min(candidates, key=lambda item: item[0])
    assert not set(groups[train]).intersection(groups[test])
    return train, test


def normalize_feature_missing(features: pd.DataFrame) -> pd.DataFrame:
    """Treat blank and whitespace-only feature strings as missing, row by row.

    This fixed normalization has no learned parameters, so applying it before
    grouping and splitting cannot use held-out statistics.
    """
    return features.replace(r"^\s*$", np.nan, regex=True)


def normalize_categorical_values(features: pd.DataFrame) -> pd.DataFrame:
    """Apply a fixed Unicode and spacing rule to categorical feature cells.

    This is a rowwise transform without learned statistics. It may be applied
    to both partitions while the held-out rows remain uncorrupted.
    """
    result = features.copy(deep=True)
    categorical = result.select_dtypes(exclude="number").columns
    for column in categorical:
        result[column] = result[column].map(
            lambda value: re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value)).strip().casefold()
            if isinstance(value, str) else value
        )
    return normalize_feature_missing(result)


def deduplicate_training_rows(features: pd.DataFrame, target: pd.Series
                              ) -> tuple[pd.DataFrame, pd.Series, int]:
    """Remove exact feature-plus-target duplicates from training rows only."""
    target_key = "__datasentry_target__"
    while target_key in features.columns:
        target_key += "_"
    key = features.copy()
    key[target_key] = target.to_numpy()
    keep = ~key.duplicated()
    removed = int((~keep).sum())
    return (features.loc[keep].reset_index(drop=True),
            target.loc[keep].reset_index(drop=True), removed)


def _estimator(model: str, seed: int, config: ExperimentConfig):
    if config.task == "classification":
        if model == "dummy":
            return DummyClassifier(strategy="most_frequent")
        if model == "logistic":
            return LogisticRegression(max_iter=1000)
        if model == "forest":
            return RandomForestClassifier(n_estimators=config.forest_estimators,
                                          min_samples_leaf=3, random_state=seed, n_jobs=1)
        # The internal early-stopping split can lose rare classes or fail on
        # small uploads. Outer held-out evaluation remains independent.
        return MLPClassifier(hidden_layer_sizes=(32,), max_iter=config.mlp_max_iter,
                             early_stopping=False, random_state=seed)
    if model == "dummy":
        return DummyRegressor(strategy="median")
    if model == "ridge":
        return Ridge(alpha=1.0)
    if model == "forest":
        return RandomForestRegressor(n_estimators=config.forest_estimators,
                                     min_samples_leaf=3, random_state=seed, n_jobs=1)
    return MLPRegressor(hidden_layer_sizes=(32,), max_iter=config.mlp_max_iter,
                        early_stopping=True, random_state=seed)


def recommend_strategy(dirty_features: pd.DataFrame, target: pd.Series,
                       group_features: pd.DataFrame, model: str,
                       config: ExperimentConfig, seed: int) -> tuple[str, float]:
    """Choose a fixed recipe with inner grouped validation on outer training rows.

    The outer test data are not an argument. A deterministic tie prefers the
    simpler median recipe, followed by IQR, then KNN.
    """
    groups = group_features.groupby(list(group_features.columns), dropna=False, sort=False).ngroup().to_numpy()
    if len(np.unique(groups)) < 3:
        raise ValueError("Validated selection needs at least three distinct training feature groups")
    if config.task == "classification":
        per_class_groups = pd.DataFrame({"label": target.to_numpy(), "group": groups}).groupby("label")["group"].nunique()
        if (per_class_groups < 3).any():
            raise ValueError("Validated classification needs at least three distinct training groups per class")
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        labels = sorted(target.unique().tolist(), key=str)
    else:
        splitter = GroupKFold(n_splits=3)
        labels = None
    folds = list(splitter.split(group_features, target, groups))
    scores = {}
    for recipe in ("median", "iqr", "knn"):
        fold_scores = []
        for inner_train, inner_valid in folds:
            x_fit = dirty_features.iloc[inner_train]
            x_valid = dirty_features.iloc[inner_valid]
            y_fit = target.iloc[inner_train]
            y_valid = target.iloc[inner_valid]
            if config.task == "classification" and y_fit.nunique() < len(labels):
                raise ValueError("An inner training fold is missing a class; use more examples per class")
            pipeline = Pipeline([
                ("preprocess", build_preprocessor(x_fit, recipe)),
                ("model", _estimator(model, seed, config)),
            ])
            pipeline.fit(x_fit, y_fit)
            predicted = pipeline.predict(x_valid)
            score = (float(f1_score(y_valid, predicted, labels=labels, average="macro", zero_division=0))
                     if config.task == "classification"
                     else float(np.sqrt(mean_squared_error(y_valid, predicted))))
            fold_scores.append(score)
        scores[recipe] = float(np.mean(fold_scores))
    chosen = (max(scores, key=scores.get) if config.task == "classification"
              else min(scores, key=scores.get))
    return chosen, scores[chosen]


def run_experiment(frame: pd.DataFrame, target: str,
                   config: ExperimentConfig | None = None) -> pd.DataFrame:
    """Evaluate every arm on identical held-out rows per seed.

    Synthetic corruption touches only copied training features. Each cleaning
    transformer and estimator is fitted only on that corrupted training copy.
    The target and held-out features are never used to choose a recipe. The
    adaptive policy is a fixed heuristic, not an optimized winner. The optional
    normalization arm applies the same fixed text rule to held-out features;
    neither held-out targets nor held-out feature statistics are used in fitting.
    """
    config = config or ExperimentConfig()
    _validate(frame, target, config)
    features = normalize_feature_missing(frame.drop(columns=[target, *config.drop_columns]))
    for column in config.categorical_columns:
        features[column] = features[column].map(lambda value: str(value) if pd.notna(value) else np.nan)
    y = (pd.to_numeric(frame[target]).astype(float) if config.task == "regression"
         else frame[target].reset_index(drop=True))
    # CSVs may contain boolean values; sklearn handles them as categories here.
    features = features.replace([np.inf, -np.inf], np.nan)
    rows: list[dict] = []
    labels = ((sorted(y.unique().tolist()) if pd.api.types.is_numeric_dtype(y)
               else sorted(y.unique().tolist(), key=str)) if config.task == "classification" else None)
    for seed in config.seeds:
        train_index, test_index = (make_group_split(features, y, seed, config.test_size)
                                   if config.task == "regression"
                                   else make_group_stratified_split(features, y, seed, config.test_size))
        x_train = features.iloc[train_index].reset_index(drop=True)
        y_train = y.iloc[train_index].reset_index(drop=True)
        x_test = features.iloc[test_index].reset_index(drop=True)
        y_test = y.iloc[test_index].reset_index(drop=True)
        split_sha = hashlib.sha256(np.asarray(sorted(test_index), dtype=np.int64).tobytes()).hexdigest()
        for mechanism in config.mechanisms:
            for level in config.levels:
                # The seed is independent of strategy/model and stable across runs.
                corruption_seed = seed * 1_000_003 + ("mcar", "mar", "extreme").index(mechanism) * 10_007 + round(level * 10_000)
                condition = corrupt_training_features(x_train, mechanism, level, corruption_seed)
                selected = select_strategy(condition.frame)
                for strategy in config.strategies:
                    for model in _models(config):
                        started = time.perf_counter()
                        validation_score = np.nan
                        if strategy == "validated":
                            actual, validation_score = recommend_strategy(
                                condition.frame, y_train, x_train, model, config, seed)
                        else:
                            actual = selected if strategy == "adaptive" else strategy
                        train_features, train_target = condition.frame, y_train
                        predict_features = x_test
                        removed = 0
                        if strategy == "dedup":
                            train_features, train_target, removed = deduplicate_training_rows(
                                train_features, train_target)
                        elif strategy == "normalize":
                            train_features = normalize_categorical_values(train_features)
                            predict_features = normalize_categorical_values(predict_features)
                        recipe = "median" if strategy in {"dedup", "normalize"} else actual
                        pipeline = Pipeline([
                            ("preprocess", build_preprocessor(train_features, recipe)),
                            ("model", _estimator(model, seed, config)),
                        ])
                        with warnings.catch_warnings(record=True) as fit_warnings:
                            warnings.simplefilter("always", ConvergenceWarning)
                            pipeline.fit(train_features, train_target)
                        for warning in fit_warnings:
                            if not issubclass(warning.category, ConvergenceWarning):
                                warnings.warn_explicit(warning.message, warning.category,
                                                       warning.filename, warning.lineno)
                        prediction = pipeline.predict(predict_features)
                        elapsed = time.perf_counter() - started
                        metrics = ({
                            "rmse": float(np.sqrt(mean_squared_error(y_test, prediction))),
                            "mae": float(mean_absolute_error(y_test, prediction)),
                            "r2": float(r2_score(y_test, prediction)),
                        } if config.task == "regression" else {
                            "accuracy": float(accuracy_score(y_test, prediction)),
                            "balanced_accuracy": float(balanced_accuracy_score(y_test, prediction)),
                            "macro_f1": float(f1_score(y_test, prediction, labels=labels,
                                                       average="macro", zero_division=0)),
                            "weighted_f1": float(f1_score(y_test, prediction, labels=labels,
                                                          average="weighted", zero_division=0)),
                            "class_labels": json.dumps([str(label) for label in labels]),
                            "train_class_support": json.dumps([int((train_target == label).sum()) for label in labels]),
                            "test_class_support": json.dumps([int((y_test == label).sum()) for label in labels]),
                            "confusion_matrix": json.dumps(confusion_matrix(y_test, prediction,
                                                                            labels=labels).tolist()),
                        })
                        if config.ordinal_target:
                            metrics["ordinal_mae"] = float(mean_absolute_error(
                                y_test.to_numpy(dtype=float), np.asarray(prediction, dtype=float)))
                        rows.append({
                            "task": config.task,
                            "seed": seed,
                            "mechanism": mechanism,
                            "level": level,
                            "strategy": strategy,
                            "selected_strategy": actual,
                            "validation_score": validation_score,
                            "preprocessing_recipe": recipe,
                            "comparison_role": ("original_reference" if level == 0 and strategy == "median"
                                                else "corrupted_minimal_repair" if level > 0 and strategy == "median"
                                                else "cleaning_alternative"),
                            "model": model,
                            **metrics,
                            "runtime_seconds": float(elapsed),
                            "convergence_warning": any(issubclass(item.category, ConvergenceWarning)
                                                       for item in fit_warnings),
                            "affected_cells": condition.affected_cells,
                            "mask_sha256": condition.mask_sha256,
                            "split_sha256": split_sha,
                            "train_rows": len(x_train),
                            "train_rows_after_cleaning": len(train_features),
                            "dedup_rows_removed": removed,
                            "test_rows": len(x_test),
                            "missing_fraction": float(condition.frame.isna().to_numpy().mean()),
                        })
    return pd.DataFrame.from_records(rows)
