"""Disease and complete-path metrics from retained EDoctor predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from .compare import _atomic_csv
from .compare_grade_control import CONTROL_EXPERIMENTS, INTERNAL_SCOPES
from .compare_zeroshot import _experiment_name


TARGETS = ("binary", "grade3")
MODEL_ORDER = (
    "shared",
    "conditional",
    "shared_known_tissue",
    "gated_abmil_multitask",
)
MODEL_LABELS = {
    "shared": "EDoctor shared",
    "conditional": "EDoctor conditional",
    "shared_known_tissue": "EDoctor shared, known tissue",
    "gated_abmil_multitask": "ABMIL disease + Grade",
}


def _find_file(
    roots: tuple[Path, ...],
    experiment: str,
    relative_path: str,
) -> Path:
    for root in roots:
        path = root / "results" / experiment / relative_path
        if path.is_file():
            return path
    raise FileNotFoundError(f"{experiment}: {relative_path}")


def _with_path_columns(
    frame: pd.DataFrame,
    *,
    use_known_tissue: bool,
) -> pd.DataFrame:
    frame = frame.copy()
    inferred_tissue = frame["sample_id"].str.split(":").str[0]
    if "actual_tissue_type" not in frame:
        frame["actual_tissue_type"] = inferred_tissue
    elif frame["actual_tissue_type"].isna().any():
        frame.loc[frame["actual_tissue_type"].isna(), "actual_tissue_type"] = (
            inferred_tissue[frame["actual_tissue_type"].isna()]
        )
    if use_known_tissue or "predicted_tissue_type" not in frame:
        frame["predicted_tissue_type"] = frame["actual_tissue_type"]
    frame["path_correct"] = (
        (frame["actual_tissue_type"] == frame["predicted_tissue_type"])
        & (frame["actual_disease_type"] == frame["predicted_disease_type"])
        & (frame["actual_grade"] == frame["predicted_grade"])
    )
    return frame


def _internal_predictions(
    roots: tuple[Path, ...],
    experiment: str,
    *,
    tissue: str,
) -> pd.DataFrame:
    path = _find_file(
        roots,
        experiment,
        "frozen/oof_predictions.csv",
    )
    frame = pd.read_csv(path)
    frame = frame[
        frame["sample_id"].str.startswith(f"{tissue}:")
    ].reset_index(drop=True)
    use_known_tissue = (
        "known_tissue" in experiment
        or "abmil_multitask" in experiment
        or "danenberg_shared" in experiment
        or "danenberg_conditional" in experiment
        or "cords_shared" in experiment
        or "cords_conditional" in experiment
    )
    return _with_path_columns(frame, use_known_tissue=use_known_tissue)


def _external_predictions(
    roots: tuple[Path, ...],
    experiment: str,
) -> pd.DataFrame:
    path = _find_file(
        roots,
        experiment,
        "external_predictions.csv",
    )
    frame = pd.read_csv(path)
    use_known_tissue = (
        "known_tissue" in experiment
        or "abmil_multitask" in experiment
    )
    return _with_path_columns(frame, use_known_tissue=use_known_tissue)


def _majority(values: pd.Series) -> object:
    modes = values.mode()
    return modes.iloc[0] if not modes.empty else values.iloc[0]


def _collapse_external(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sample_id, group in frame.groupby("sample_id", sort=False):
        path_strings = (
            group["predicted_tissue_type"].astype(str)
            + "|"
            + group["predicted_disease_type"].astype(str)
            + "|"
            + group["predicted_grade"].astype(str)
        )
        majority_path = _majority(path_strings)
        tissue, disease, grade = str(majority_path).split("|", 2)
        row = {
            "sample_id": sample_id,
            "actual_tissue_type": group["actual_tissue_type"].iloc[0],
            "actual_disease_type": group["actual_disease_type"].iloc[0],
            "actual_grade": group["actual_grade"].iloc[0],
            "predicted_tissue_type": tissue,
            "predicted_disease_type": disease,
            "predicted_grade": grade,
        }
        row["path_correct"] = (
            row["actual_tissue_type"] == row["predicted_tissue_type"]
            and row["actual_disease_type"] == row["predicted_disease_type"]
            and row["actual_grade"] == row["predicted_grade"]
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _macro_f1(
    actual: pd.Series,
    predicted: pd.Series,
) -> float:
    labels = np.unique(
        np.concatenate([actual.astype(str), predicted.astype(str)])
    )
    return float(
        f1_score(
            actual,
            predicted,
            labels=labels,
            average="macro",
            zero_division=0,
        )
    )


def _bootstrap_ci(
    values: np.ndarray,
    *,
    seed: int,
    samples: int = 2_000,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(samples, len(values)))
    bootstrapped = values[draws].mean(axis=1)
    return tuple(np.quantile(bootstrapped, [0.025, 0.975]).tolist())


def _bootstrap_f1_ci(
    actual: np.ndarray,
    predicted: np.ndarray,
    *,
    seed: int,
    samples: int = 2_000,
) -> tuple[float, float]:
    labels = np.unique(np.concatenate([actual, predicted]))
    label_index = {label: index for index, label in enumerate(labels)}
    actual_index = np.asarray(
        [label_index[value] for value in actual],
        dtype=np.int64,
    )
    predicted_index = np.asarray(
        [label_index[value] for value in predicted],
        dtype=np.int64,
    )
    rng = np.random.default_rng(seed)
    draws = rng.integers(
        0,
        len(actual),
        size=(samples, len(actual)),
    )
    sampled_actual = actual_index[draws]
    sampled_predicted = predicted_index[draws]
    class_scores = []
    for class_index in range(len(labels)):
        true_positive = np.sum(
            (sampled_actual == class_index)
            & (sampled_predicted == class_index),
            axis=1,
        )
        denominator = np.sum(
            sampled_actual == class_index,
            axis=1,
        ) + np.sum(
            sampled_predicted == class_index,
            axis=1,
        )
        class_scores.append(
            np.divide(
                2 * true_positive,
                denominator,
                out=np.zeros_like(true_positive, dtype=float),
                where=denominator > 0,
            )
        )
    bootstrapped = np.mean(np.stack(class_scores, axis=1), axis=1)
    return tuple(np.quantile(bootstrapped, [0.025, 0.975]).tolist())


def _summarize(
    frame: pd.DataFrame,
    *,
    external: bool,
    seed: int,
) -> dict[str, float | int]:
    if external:
        fold_disease = []
        fold_path = []
        for _fold, group in frame.groupby("fold", sort=True):
            fold_disease.append(
                _macro_f1(
                    group["actual_disease_type"],
                    group["predicted_disease_type"],
                )
            )
            fold_path.append(float(group["path_correct"].mean()))
        patient = _collapse_external(frame)
    else:
        fold_disease = [
            _macro_f1(
                group["actual_disease_type"],
                group["predicted_disease_type"],
            )
            for _fold, group in frame.groupby("fold", sort=True)
        ]
        fold_path = [
            float(group["path_correct"].mean())
            for _fold, group in frame.groupby("fold", sort=True)
        ]
        patient = frame
    patient_disease = _macro_f1(
        patient["actual_disease_type"],
        patient["predicted_disease_type"],
    )
    patient_tissue_accuracy = float(
        accuracy_score(
            patient["actual_tissue_type"],
            patient["predicted_tissue_type"],
        )
    )
    patient_path = patient["path_correct"].astype(float).to_numpy()
    disease_ci = _bootstrap_f1_ci(
        patient["actual_disease_type"].astype(str).to_numpy(),
        patient["predicted_disease_type"].astype(str).to_numpy(),
        seed=seed,
    )
    path_ci = _bootstrap_ci(patient_path, seed=seed + 1)
    return {
        "n_folds": len(fold_disease),
        "n_patients": int(len(patient)),
        "fold_disease_macro_f1": float(np.mean(fold_disease)),
        "fold_disease_macro_f1_std": float(
            np.std(fold_disease, ddof=1)
        ),
        "patient_disease_macro_f1": patient_disease,
        "patient_disease_ci95_low": disease_ci[0],
        "patient_disease_ci95_high": disease_ci[1],
        "tissue_accuracy": patient_tissue_accuracy,
        "fold_path_accuracy": float(np.mean(fold_path)),
        "fold_path_accuracy_std": float(np.std(fold_path, ddof=1)),
        "patient_path_accuracy": float(patient_path.mean()),
        "patient_path_ci95_low": path_ci[0],
        "patient_path_ci95_high": path_ci[1],
    }


def _internal_experiments(target: str, tissue: str) -> tuple[dict, dict]:
    local = {
        **INTERNAL_SCOPES[target][tissue],
        **CONTROL_EXPERIMENTS[target][tissue],
    }
    return local, CONTROL_EXPERIMENTS[target]["all"]


def build_path_metrics(
    *,
    internal_suite: Path,
    control_suite: Path,
    external_suite: Path,
    seed: int,
) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        for tissue in ("danenberg", "cords"):
            local, pooled = _internal_experiments(target, tissue)
            for model in MODEL_ORDER:
                for training, experiments in (
                    ("local", local),
                    ("pooled", pooled),
                ):
                    if model == "shared_known_tissue" and training == "local":
                        continue
                    experiment = experiments[model]
                    frame = _internal_predictions(
                        (control_suite, internal_suite),
                        experiment,
                        tissue=tissue,
                    )
                    rows.append(
                        {
                            "domain": "internal",
                            "target": target,
                            "tissue": tissue,
                            "training": training,
                            "model": model,
                            "experiment": experiment,
                            **_summarize(
                                frame,
                                external=False,
                                seed=seed,
                            ),
                        }
                    )
        for training in ("danenberg", "pooled"):
            for model in MODEL_ORDER:
                experiment = _experiment_name(training, target, model)
                frame = _external_predictions(
                    (external_suite,),
                    experiment,
                )
                rows.append(
                    {
                        "domain": "jackson",
                        "target": target,
                        "tissue": "breast",
                        "training": training,
                        "model": model,
                        "experiment": experiment,
                        **_summarize(
                            frame,
                            external=True,
                            seed=seed,
                        ),
                    }
                )
    return pd.DataFrame(rows)


def plot_path_metrics(metrics: pd.DataFrame, path: Path) -> None:
    """Plot patient-level disease Macro-F1 and complete-path accuracy."""

    columns = (
        ("internal", "danenberg", "local", "Breast only"),
        ("internal", "danenberg", "pooled", "Pooled on breast"),
        ("internal", "cords", "local", "Lung only"),
        ("internal", "cords", "pooled", "Pooled on lung"),
        ("jackson", "breast", "danenberg", "Jackson: breast-only"),
        ("jackson", "breast", "pooled", "Jackson: breast+lung"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(17, 11))
    for row_index, target in enumerate(TARGETS):
        for column_index, (metric, label) in enumerate(
            (
                ("patient_disease_macro_f1", "Disease Macro-F1"),
                ("patient_path_accuracy", "Complete-path accuracy"),
            )
        ):
            axis = axes[row_index, column_index]
            matrix = np.full((len(MODEL_ORDER), len(columns)), np.nan)
            for model_index, model in enumerate(MODEL_ORDER):
                for column, (
                    domain,
                    tissue,
                    training,
                    _domain_label,
                ) in enumerate(columns):
                    subset = metrics[
                        (metrics["target"] == target)
                        & (metrics["domain"] == domain)
                        & (metrics["tissue"] == tissue)
                        & (metrics["training"] == training)
                        & (metrics["model"] == model)
                    ]
                    if not subset.empty:
                        matrix[model_index, column] = float(
                            subset.iloc[0][metric]
                        )
            axis.imshow(
                matrix,
                cmap="YlGnBu",
                vmin=0,
                vmax=1,
                aspect="auto",
            )
            for model_index in range(matrix.shape[0]):
                for column in range(matrix.shape[1]):
                    value = matrix[model_index, column]
                    if np.isfinite(value):
                        axis.text(
                            column,
                            model_index,
                            f"{value:.2f}",
                            ha="center",
                            va="center",
                            fontsize=8,
                            color="white" if value > 0.55 else "black",
                        )
            axis.set_xticks(range(len(columns)))
            axis.set_xticklabels(
                [column[3] for column in columns],
                rotation=30,
                ha="right",
                fontsize=8,
            )
            axis.set_yticks(range(len(MODEL_ORDER)))
            if column_index == 0:
                axis.set_yticklabels(
                    [MODEL_LABELS[model] for model in MODEL_ORDER],
                    fontsize=9,
                )
            else:
                axis.set_yticklabels([])
            axis.set_title(f"{target} Grade: {label}")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.subplots_adjust(
        left=0.19,
        right=0.87,
        bottom=0.14,
        top=0.93,
        wspace=0.06,
        hspace=0.34,
    )
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize disease Macro-F1 and complete tissue-disease-Grade "
            "path accuracy from EDoctor prediction archives."
        )
    )
    parser.add_argument(
        "--internal-suite",
        type=Path,
        default=Path("results/edoctor_suite"),
    )
    parser.add_argument(
        "--control-suite",
        type=Path,
        default=Path("results/edoctor_grade_control_aligned"),
    )
    parser.add_argument(
        "--external-suite",
        type=Path,
        default=Path("results/edoctor_crossdomain"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/edoctor_full_matrix_analysis"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    metrics = build_path_metrics(
        internal_suite=args.internal_suite,
        control_suite=args.control_suite,
        external_suite=args.external_suite,
        seed=args.seed,
    )
    _atomic_csv(metrics, args.output_dir / "path_metrics.csv")
    plot_path_metrics(
        metrics,
        args.output_dir / "disease_and_path_metrics.png",
    )
    print(args.output_dir / "path_metrics.csv")


if __name__ == "__main__":
    main()
