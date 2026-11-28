"""Probability-producing classical estimators and grouped tuning."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC


@dataclass(frozen=True)
class EstimatorSpec:
    name: str
    description: str
    build: Callable[[], Pipeline]
    parameter_grid: dict[str, list[object]]
    max_pooled_dimension: int | None = None


@dataclass
class FitResult:
    probabilities: np.ndarray
    selected_parameters: dict[str, object]
    tuning_status: str
    fit_seconds: float


def _prefixed_steps(
    model: object,
    *,
    include_scaler: bool = True,
) -> list[tuple[str, object]]:
    steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if include_scaler:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return steps


def _logistic_l2(seed: int, class_weight: str | None) -> Pipeline:
    return Pipeline(
        _prefixed_steps(
            LogisticRegression(
                C=1.0,
                class_weight=class_weight,
                max_iter=10_000,
                random_state=seed,
                solver="lbfgs",
            )
        )
    )


def _logistic_elastic_net(seed: int, class_weight: str | None) -> Pipeline:
    del seed
    return Pipeline(
        _prefixed_steps(
            LogisticRegression(
                C=1.0,
                class_weight=class_weight,
                l1_ratio=0.5,
                max_iter=20_000,
                penalty="elasticnet",
                solver="saga",
                tol=1e-3,
            )
        )
    )


def _linear_svm(seed: int, class_weight: str | None) -> Pipeline:
    return Pipeline(
        _prefixed_steps(
            CalibratedClassifierCV(
                LinearSVC(
                    C=1.0,
                    class_weight=class_weight,
                    dual="auto",
                    max_iter=20_000,
                    random_state=seed,
                ),
                cv=3,
                method="sigmoid",
            )
        )
    )


def _rbf_svm(seed: int, class_weight: str | None) -> Pipeline:
    return Pipeline(
        _prefixed_steps(
            SVC(
                C=1.0,
                class_weight=class_weight,
                gamma="scale",
                kernel="rbf",
                probability=True,
                random_state=seed,
            )
        )
    )


def _pca_logistic(seed: int, class_weight: str | None) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=32, random_state=seed)),
            (
                "model",
                LogisticRegression(
                    C=1.0,
                    class_weight=class_weight,
                    max_iter=10_000,
                    random_state=seed,
                    solver="lbfgs",
                ),
            ),
        ]
    )


def _pca_rbf_svm(seed: int, class_weight: str | None) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=32, random_state=seed)),
            (
                "model",
                SVC(
                    C=1.0,
                    class_weight=class_weight,
                    gamma="scale",
                    kernel="rbf",
                    probability=True,
                    random_state=seed,
                ),
            ),
        ]
    )


def _extra_trees(seed: int, class_weight: str | None) -> Pipeline:
    return Pipeline(
        _prefixed_steps(
            ExtraTreesClassifier(
                class_weight=class_weight,
                max_features="sqrt",
                min_samples_leaf=2,
                n_estimators=400,
                n_jobs=1,
                random_state=seed,
            ),
            include_scaler=False,
        )
    )


def _random_forest(seed: int, class_weight: str | None) -> Pipeline:
    return Pipeline(
        _prefixed_steps(
            RandomForestClassifier(
                class_weight=class_weight,
                max_features="sqrt",
                min_samples_leaf=2,
                n_estimators=400,
                n_jobs=1,
                random_state=seed,
            ),
            include_scaler=False,
        )
    )


def _hist_gradient_boosting(seed: int, class_weight: str | None) -> Pipeline:
    return Pipeline(
        _prefixed_steps(
            HistGradientBoostingClassifier(
                class_weight=class_weight,
                early_stopping=True,
                learning_rate=0.05,
                l2_regularization=1e-3,
                max_iter=250,
                max_leaf_nodes=31,
                min_samples_leaf=10,
                random_state=seed,
            ),
            include_scaler=False,
        )
    )


def build_model_specs(
    selected: tuple[str, ...],
    *,
    class_weight: str | None,
    seed: int,
) -> list[EstimatorSpec]:
    specs = [
        EstimatorSpec(
            name="prior",
            description="Training-fold class-prior baseline",
            build=lambda: Pipeline(
                [("model", DummyClassifier(strategy="prior"))]
            ),
            parameter_grid={},
        ),
        EstimatorSpec(
            name="logistic_l2",
            description="L2-regularized multinomial logistic regression",
            build=lambda: _logistic_l2(seed, class_weight),
            parameter_grid={"model__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        EstimatorSpec(
            name="logistic_elastic_net",
            description="Elastic-net logistic regression",
            build=lambda: _logistic_elastic_net(seed, class_weight),
            parameter_grid={
                "model__C": [0.1, 1.0],
                "model__l1_ratio": [0.2, 0.5, 0.8],
            },
        ),
        EstimatorSpec(
            name="linear_svm",
            description="Calibrated linear support-vector classifier",
            build=lambda: _linear_svm(seed, class_weight),
            parameter_grid={
                "model__estimator__C": [0.01, 0.1, 1.0, 10.0]
            },
        ),
        EstimatorSpec(
            name="shrinkage_lda",
            description="LDA with automatically selected shrinkage",
            build=lambda: Pipeline(
                _prefixed_steps(
                    LinearDiscriminantAnalysis(
                        shrinkage="auto",
                        solver="lsqr",
                    )
                )
            ),
            parameter_grid={},
        ),
        EstimatorSpec(
            name="pca_logistic",
            description="PCA followed by L2 logistic regression",
            build=lambda: _pca_logistic(seed, class_weight),
            parameter_grid={
                "pca__n_components": [16, 32, 64],
                "model__C": [0.01, 0.1, 1.0],
            },
        ),
        EstimatorSpec(
            name="pca_rbf_svm",
            description="PCA followed by an RBF support-vector classifier",
            build=lambda: _pca_rbf_svm(seed, class_weight),
            parameter_grid={
                "pca__n_components": [16, 32, 64],
                "model__C": [0.1, 1.0, 10.0],
                "model__gamma": ["scale", 0.01, 0.001],
            },
        ),
        EstimatorSpec(
            name="extra_trees",
            description="ExtraTrees nonlinear sanity check",
            build=lambda: _extra_trees(seed, class_weight),
            parameter_grid={
                "model__max_features": ["sqrt", 0.1],
                "model__min_samples_leaf": [1, 3],
            },
            max_pooled_dimension=1200,
        ),
        EstimatorSpec(
            name="random_forest",
            description="Random-forest nonlinear sanity check",
            build=lambda: _random_forest(seed, class_weight),
            parameter_grid={
                "model__max_features": ["sqrt", 0.1],
                "model__min_samples_leaf": [1, 3],
            },
            max_pooled_dimension=1200,
        ),
        EstimatorSpec(
            name="hist_gradient_boosting",
            description="Histogram gradient-boosted trees",
            build=lambda: _hist_gradient_boosting(seed, class_weight),
            parameter_grid={
                "model__learning_rate": [0.05, 0.1],
                "model__max_leaf_nodes": [15, 31],
            },
            max_pooled_dimension=1200,
        ),
    ]
    requested = set(selected)
    known = {spec.name for spec in specs}
    unknown = requested - known
    if unknown:
        raise ValueError("Unknown classical models: " + ", ".join(sorted(unknown)))
    return [spec for spec in specs if spec.name in requested]


def available_model_names() -> tuple[str, ...]:
    return (
        "prior",
        "logistic_l2",
        "logistic_elastic_net",
        "linear_svm",
        "shrinkage_lda",
        "pca_logistic",
        "pca_rbf_svm",
        "extra_trees",
        "random_forest",
        "hist_gradient_boosting",
    )


def _inner_grouped_splits(
    labels: np.ndarray,
    groups: np.ndarray,
    max_splits: int,
    random_state: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    unique_groups = np.unique(groups)
    class_counts = np.bincount(labels)
    nonzero_counts = class_counts[class_counts > 0]
    if len(nonzero_counts) < 2:
        return []
    splits = min(
        max_splits,
        int(nonzero_counts.min()),
        len(unique_groups),
    )
    if splits < 2:
        return []

    splitter = StratifiedGroupKFold(
        n_splits=splits,
        shuffle=True,
        random_state=random_state,
    )
    valid_splits: list[tuple[np.ndarray, np.ndarray]] = []
    expected_classes = set(np.unique(labels))
    for train_indices, validation_indices in splitter.split(
        np.zeros(len(labels)),
        labels,
        groups=groups,
    ):
        if (
            set(np.unique(labels[train_indices])) == expected_classes
            and set(np.unique(labels[validation_indices])) == expected_classes
        ):
            valid_splits.append((train_indices, validation_indices))
    return valid_splits if len(valid_splits) >= 2 else []


def _clean_design(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    return np.where(np.isfinite(values), values, np.nan)


def fit_and_predict(
    spec: EstimatorSpec,
    features_train: np.ndarray,
    labels_train: np.ndarray,
    groups_train: np.ndarray,
    features_evaluation: np.ndarray,
    num_classes: int,
    *,
    tune: bool,
    inner_folds: int,
    n_jobs: int,
    tuning_seed: int = 0,
) -> FitResult:
    """Fit one estimator on an outer training fold and return probabilities."""

    started = time.perf_counter()
    features_train = _clean_design(features_train)
    features_evaluation = _clean_design(features_evaluation)
    estimator = spec.build()
    if "pca" in estimator.named_steps:
        safe_components = max(
            1,
            min(
                int(estimator.named_steps["pca"].n_components),
                features_train.shape[0] - 1,
                features_train.shape[1],
            ),
        )
        estimator.set_params(pca__n_components=safe_components)
    selected_parameters: dict[str, object] = {}
    tuning_status = "fixed"

    if tune and spec.parameter_grid:
        splits = _inner_grouped_splits(
            labels_train,
            groups_train,
            inner_folds,
            random_state=tuning_seed,
        )
        if splits:
            parameter_grid = {
                parameter: [
                    value
                    for value in values
                    if parameter != "pca__n_components"
                    or int(value) <= features_train.shape[0] - 1
                ]
                for parameter, values in spec.parameter_grid.items()
            }
            parameter_grid = {
                parameter: values
                for parameter, values in parameter_grid.items()
                if values
            }
            search = GridSearchCV(
                estimator,
                parameter_grid,
                cv=splits,
                error_score=np.nan,
                n_jobs=n_jobs,
                refit=True,
                scoring="neg_log_loss",
            )
            try:
                search.fit(features_train, labels_train)
                estimator = search.best_estimator_
                selected_parameters = dict(search.best_params_)
                tuning_status = "nested_grouped_grid"
            except (ValueError, RuntimeError):
                estimator = clone(estimator)
                estimator.fit(features_train, labels_train)
                tuning_status = "fixed_after_tuning_failure"
        else:
            estimator.fit(features_train, labels_train)
            tuning_status = "fixed_insufficient_inner_groups"
    else:
        estimator.fit(features_train, labels_train)

    fitted_probabilities = np.asarray(
        estimator.predict_proba(features_evaluation),
        dtype=np.float64,
    )
    probabilities = np.zeros(
        (len(features_evaluation), num_classes),
        dtype=np.float64,
    )
    for fitted_index, class_index in enumerate(estimator.classes_):
        probabilities[:, int(class_index)] = fitted_probabilities[:, fitted_index]
    sums = probabilities.sum(axis=1, keepdims=True)
    if np.any(sums <= 0):
        raise ValueError("Classifier returned probabilities with zero row sums.")
    probabilities /= sums
    elapsed = time.perf_counter() - started
    return FitResult(
        probabilities=probabilities,
        selected_parameters=selected_parameters,
        tuning_status=tuning_status,
        fit_seconds=elapsed,
    )
