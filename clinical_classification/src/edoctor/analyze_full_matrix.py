"""Patient-level statistics and plots for the aligned EDoctor matrix."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from clinical_benchmark.engine import _paired_delta_statistics

from .compare import _atomic_csv, holm_adjust
from .compare_grade_control import (
    CONTROL_EXPERIMENTS,
    INTERNAL_SCOPES,
)
from .compare_zeroshot import MODELS as EXTERNAL_MODELS
from .compare_zeroshot import _experiment_name


TARGETS = ("binary", "grade3")
INTERNAL_MODELS = (
    "flat",
    "shared",
    "conditional",
    "shared_known_tissue",
    "gated_abmil",
    "gated_abmil_multitask",
)
TRANSFER_MODELS = (
    "flat",
    "shared",
    "conditional",
    "gated_abmil",
    "gated_abmil_multitask",
)
MODEL_LABELS = {
    "flat": "EDoctor flat",
    "shared": "EDoctor shared",
    "conditional": "EDoctor conditional",
    "shared_known_tissue": "EDoctor shared + known tissue",
    "gated_abmil": "ABMIL (Grade)",
    "gated_abmil_multitask": "ABMIL (disease + Grade)",
}
MODEL_COLORS = {
    "flat": "#78909c",
    "shared": "#42a5f5",
    "conditional": "#ab47bc",
    "shared_known_tissue": "#7e57c2",
    "gated_abmil": "#455a64",
    "gated_abmil_multitask": "#26a69a",
}
DOMAIN_LABELS = {
    ("internal", "danenberg", "local"): "Breast only",
    ("internal", "danenberg", "pooled"): "Pooled on breast",
    ("internal", "cords", "local"): "Lung only",
    ("internal", "cords", "pooled"): "Pooled on lung",
    ("jackson", "danenberg", "local"): "Jackson: breast-trained",
    ("jackson", "danenberg", "pooled"): "Jackson: breast+lung-trained",
}


def _run_dir(
    roots: tuple[Path, ...],
    experiment: str,
    *,
    external: bool,
) -> Path:
    fold_name = (
        "external_fold_metrics.csv" if external else "fold_metrics.csv"
    )
    for root in roots:
        run = root / "results" / experiment
        probe = run / fold_name if external else run / "frozen" / fold_name
        if probe.is_file():
            return run
    raise FileNotFoundError(f"No completed run found for {experiment}")


def _load_fold_metrics(
    roots: tuple[Path, ...],
    experiment: str,
    *,
    external: bool,
) -> pd.DataFrame:
    run = _run_dir(roots, experiment, external=external)
    path = (
        run / "external_fold_metrics.csv"
        if external
        else run / "frozen" / "fold_metrics.csv"
    )
    return pd.read_csv(path)


def _collapse_patient(
    frame: pd.DataFrame,
    *,
    external: bool,
) -> pd.DataFrame:
    if not external:
        return (
            frame[["sample_id", "actual_grade", "predicted_grade", "fold"]]
            .drop_duplicates("sample_id")
            .reset_index(drop=True)
        )
    majority = (
        frame.groupby("sample_id", sort=False)["predicted_grade"]
        .agg(lambda values: values.mode().iloc[0])
        .rename("predicted_grade")
    )
    actual = (
        frame.groupby("sample_id", sort=False)["actual_grade"]
        .first()
    )
    result = pd.concat([actual, majority], axis=1).reset_index()
    result["fold"] = -1
    return result


def _load_predictions(
    roots: tuple[Path, ...],
    experiment: str,
    *,
    external: bool,
    dataset: str | None = None,
) -> pd.DataFrame:
    run = _run_dir(roots, experiment, external=external)
    probability_path = run / (
        "external_probabilities.npz"
        if external
        else "frozen/oof_probabilities.npz"
    )
    if probability_path.is_file():
        with np.load(probability_path) as archive:
            sample_id = archive["sample_id"].astype(str)
            actual = archive["actual_grade"].astype(str)
            fold = archive["fold"].astype(np.int64)
            probabilities = archive["probabilities_grade"].astype(float)
            classes = (
                archive["classes_grade"].astype(str)
                if "classes_grade" in archive
                else None
            )
        frame = pd.DataFrame(
            {
                "sample_id": sample_id,
                "actual_grade": actual,
                "fold": fold,
            }
        )
        if external:
            averaged = (
                pd.DataFrame(probabilities)
                .groupby(frame["sample_id"], sort=False)
                .mean()
            )
            frame = (
                frame.groupby("sample_id", sort=False)
                .agg(
                    actual_grade=("actual_grade", "first"),
                    fold=("fold", "first"),
                )
                .reset_index()
            )
            probabilities = averaged.to_numpy()
        if classes is None:
            predicted_index = probabilities.argmax(axis=1)
            raise ValueError(
                f"Probability archive lacks class labels: {probability_path} "
                f"(prediction indices {predicted_index[:3].tolist()})"
            )
        frame["predicted_grade"] = np.asarray(classes)[
            probabilities.argmax(axis=1)
        ]
    else:
        file_name = (
            "external_predictions.csv"
            if external
            else "frozen/oof_predictions.csv"
        )
        frame = pd.read_csv(run / file_name)
        frame = _collapse_patient(frame, external=external)
    if dataset is not None:
        frame = frame[
            frame["sample_id"].str.startswith(f"{dataset}:")
        ].reset_index(drop=True)
    return frame


def _macro_f1(
    actual: np.ndarray,
    predicted: np.ndarray,
    classes: np.ndarray,
) -> float:
    return float(
        f1_score(
            actual,
            predicted,
            labels=classes,
            average="macro",
            zero_division=0,
        )
    )


def _paired_patient_statistics(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    metric: str,
    seed: int,
    permutations: int = 5_000,
    bootstrap: int = 2_000,
) -> dict[str, float | int]:
    paired = left.merge(
        right,
        on="sample_id",
        suffixes=("_left", "_right"),
    )
    if not (
        paired["actual_grade_left"] == paired["actual_grade_right"]
    ).all():
        raise ValueError("Paired models disagree on patient labels.")
    actual = paired["actual_grade_left"].astype(str).to_numpy()
    predicted_left = paired["predicted_grade_left"].astype(str).to_numpy()
    predicted_right = paired["predicted_grade_right"].astype(str).to_numpy()
    classes = np.unique(np.concatenate([actual, predicted_left, predicted_right]))
    scorer = (
        _macro_f1
        if metric == "macro_f1"
        else lambda y, p, _c: float(accuracy_score(y, p))
    )
    observed = scorer(actual, predicted_right, classes) - scorer(
        actual,
        predicted_left,
        classes,
    )
    rng = np.random.default_rng(seed)
    randomized = np.empty(permutations, dtype=float)
    for index in range(permutations):
        swap = rng.random(len(paired)) < 0.5
        permuted_left = np.where(swap, predicted_right, predicted_left)
        permuted_right = np.where(swap, predicted_left, predicted_right)
        randomized[index] = scorer(actual, permuted_right, classes) - scorer(
            actual,
            permuted_left,
            classes,
        )
    p_value = float(
        (1 + np.sum(np.abs(randomized) >= abs(observed) - 1e-12))
        / (permutations + 1)
    )

    bootstrapped = np.empty(bootstrap, dtype=float)
    for index in range(bootstrap):
        sample = rng.integers(0, len(paired), len(paired))
        bootstrapped[index] = scorer(
            actual[sample],
            predicted_right[sample],
            classes,
        ) - scorer(
            actual[sample],
            predicted_left[sample],
            classes,
        )
    ci_low, ci_high = np.quantile(bootstrapped, [0.025, 0.975])
    return {
        "n_patients": int(len(paired)),
        "patient_left": scorer(actual, predicted_left, classes),
        "patient_right": scorer(actual, predicted_right, classes),
        "patient_delta": observed,
        "patient_ci95_low": float(ci_low),
        "patient_ci95_high": float(ci_high),
        "patient_signflip_p": p_value,
    }


def _fold_statistics(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    seed: int,
    metric: str = "macro_f1",
) -> dict[str, float | int]:
    paired = left[["fold", metric]].merge(
        right[["fold", metric]],
        on="fold",
        suffixes=("_left", "_right"),
    )
    deltas = (
        paired[f"{metric}_right"] - paired[f"{metric}_left"]
    ).to_numpy()
    stats = _paired_delta_statistics(deltas, seed)
    return {
        "n_folds": int(len(paired)),
        "fold_left": float(paired[f"{metric}_left"].mean()),
        "fold_right": float(paired[f"{metric}_right"].mean()),
        "fold_delta": stats["delta_mean"],
        "fold_delta_std": stats["delta_std"],
        "fold_delta_ci95_low": stats["delta_ci95_low"],
        "fold_delta_ci95_high": stats["delta_ci95_high"],
        "fold_signflip_p": stats["paired_signflip_p"],
        "right_fold_wins": int(stats["finetune_wins"]),
    }


def _fold_metrics_from_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    classes = np.unique(
        np.concatenate(
            [
                frame["actual_grade"].astype(str).to_numpy(),
                frame["predicted_grade"].astype(str).to_numpy(),
            ]
        )
    )
    for fold, group in frame.groupby("fold", sort=True):
        rows.append(
            {
                "fold": int(fold),
                "accuracy": float(
                    accuracy_score(
                        group["actual_grade"].astype(str),
                        group["predicted_grade"].astype(str),
                    )
                ),
                "macro_f1": _macro_f1(
                    group["actual_grade"].astype(str).to_numpy(),
                    group["predicted_grade"].astype(str).to_numpy(),
                    classes,
                ),
            }
        )
    return pd.DataFrame(rows)


def _internal_experiments(target: str, tissue: str) -> tuple[dict, dict]:
    local = {
        **INTERNAL_SCOPES[target][tissue],
        **CONTROL_EXPERIMENTS[target][tissue],
    }
    pooled = CONTROL_EXPERIMENTS[target]["all"]
    return local, pooled


def _external_experiment(
    training_scope: str,
    target: str,
    model: str,
) -> str:
    return _experiment_name(training_scope, target, model)


def build_transfer_table(
    *,
    internal_suite: Path,
    control_suite: Path,
    external_suite: Path,
    seed: int,
    permutations: int = 5_000,
    bootstrap: int = 2_000,
) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        for tissue in ("danenberg", "cords"):
            local, pooled = _internal_experiments(target, tissue)
            for model in TRANSFER_MODELS:
                local_predictions = _load_predictions(
                    (control_suite, internal_suite),
                    local[model],
                    external=False,
                    dataset=tissue,
                )
                pooled_predictions = _load_predictions(
                    (control_suite,),
                    pooled[model],
                    external=False,
                    dataset=tissue,
                )
                local_folds = _fold_metrics_from_predictions(local_predictions)
                pooled_folds = _fold_metrics_from_predictions(pooled_predictions)
                for metric in ("macro_f1", "accuracy"):
                    rows.append(
                        {
                            "domain": "internal",
                            "target": target,
                            "tissue": tissue,
                            "model": model,
                            "metric": metric,
                            "left_training": "tissue_only",
                            "right_training": "pooled",
                            **_fold_statistics(
                                local_folds,
                                pooled_folds,
                                seed=seed,
                                metric=metric,
                            ),
                            **_paired_patient_statistics(
                                local_predictions,
                                pooled_predictions,
                                metric=metric,
                                seed=seed,
                                permutations=permutations,
                                bootstrap=bootstrap,
                            ),
                        }
                    )
        for model in EXTERNAL_MODELS:
            breast_predictions = _load_predictions(
                (external_suite,),
                _external_experiment("danenberg", target, model),
                external=True,
            )
            pooled_predictions = _load_predictions(
                (external_suite,),
                _external_experiment("pooled", target, model),
                external=True,
            )
            breast_folds = _load_fold_metrics(
                (external_suite,),
                _external_experiment("danenberg", target, model),
                external=True,
            )
            pooled_folds = _load_fold_metrics(
                (external_suite,),
                _external_experiment("pooled", target, model),
                external=True,
            )
            for metric in ("macro_f1", "accuracy"):
                rows.append(
                    {
                        "domain": "jackson",
                        "target": target,
                        "tissue": "breast",
                        "model": model,
                        "metric": metric,
                        "left_training": "danenberg_only",
                        "right_training": "pooled",
                        **_fold_statistics(
                            breast_folds,
                            pooled_folds,
                            seed=seed,
                            metric=metric,
                        ),
                        **_paired_patient_statistics(
                            breast_predictions,
                            pooled_predictions,
                            metric=metric,
                            seed=seed,
                            permutations=permutations,
                            bootstrap=bootstrap,
                        ),
                    }
                )
    result = pd.DataFrame(rows)
    result["fold_p_holm"] = np.nan
    result["patient_p_holm"] = np.nan
    for _keys, group in result.groupby(
        ["domain", "target", "tissue", "metric"],
        sort=False,
    ):
        result.loc[group.index, "fold_p_holm"] = holm_adjust(
            group["fold_signflip_p"].tolist()
        )
        result.loc[group.index, "patient_p_holm"] = holm_adjust(
            group["patient_signflip_p"].tolist()
        )
    result["patient_p_global_holm"] = np.nan
    result["fold_p_global_holm"] = np.nan
    for _keys, group in result.groupby(["target", "metric"], sort=False):
        result.loc[group.index, "patient_p_global_holm"] = holm_adjust(
            group["patient_signflip_p"].tolist()
        )
        result.loc[group.index, "fold_p_global_holm"] = holm_adjust(
            group["fold_signflip_p"].tolist()
        )
    denominator = result["patient_left"].abs().clip(lower=1e-12)
    result["relative_patient_delta"] = (
        result["patient_delta"] / denominator
    )
    result["patient_significant_holm"] = (
        (result["patient_p_holm"] < 0.05)
        & (result["patient_ci95_low"] > 0)
    ) | (
        (result["patient_p_holm"] < 0.05)
        & (result["patient_ci95_high"] < 0)
    )
    result["fold_significant_holm"] = (
        (result["fold_p_holm"] < 0.05)
        & (result["fold_delta_ci95_low"] > 0)
    ) | (
        (result["fold_p_holm"] < 0.05)
        & (result["fold_delta_ci95_high"] < 0)
    )
    result["patient_significant_global"] = (
        (result["patient_p_global_holm"] < 0.05)
        & (result["patient_ci95_low"] > 0)
    ) | (
        (result["patient_p_global_holm"] < 0.05)
        & (result["patient_ci95_high"] < 0)
    )
    result["fold_significant_global"] = (
        (result["fold_p_global_holm"] < 0.05)
        & (result["fold_delta_ci95_low"] > 0)
    ) | (
        (result["fold_p_global_holm"] < 0.05)
        & (result["fold_delta_ci95_high"] < 0)
    )
    return result


def build_model_summary(
    *,
    internal_suite: Path,
    control_suite: Path,
    external_suite: Path,
) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        for tissue in ("danenberg", "cords"):
            local, pooled = _internal_experiments(target, tissue)
            for model in INTERNAL_MODELS:
                for source, experiments in (
                    ("local", local),
                    ("pooled", pooled),
                ):
                    if model not in experiments:
                        continue
                    predictions = _load_predictions(
                        (control_suite, internal_suite),
                        experiments[model],
                        external=False,
                        dataset=tissue,
                    )
                    folds = _fold_metrics_from_predictions(predictions)
                    rows.append(
                        {
                            "domain": "internal",
                            "target": target,
                            "tissue": tissue,
                            "training": source,
                            "model": model,
                            "fold_macro_f1": float(folds["macro_f1"].mean()),
                            "fold_macro_f1_std": float(
                                folds["macro_f1"].std(ddof=1)
                            ),
                            "patient_macro_f1": _macro_f1(
                                predictions["actual_grade"].astype(str).to_numpy(),
                                predictions["predicted_grade"].astype(str).to_numpy(),
                                np.unique(
                                    np.concatenate(
                                        [
                                            predictions["actual_grade"]
                                            .astype(str)
                                            .to_numpy(),
                                            predictions["predicted_grade"]
                                            .astype(str)
                                            .to_numpy(),
                                        ]
                                    )
                                ),
                            ),
                            "n_patients": int(len(predictions)),
                        }
                    )
        for source in ("danenberg", "pooled"):
            for model in EXTERNAL_MODELS:
                experiment = _external_experiment(source, target, model)
                predictions = _load_predictions(
                    (external_suite,),
                    experiment,
                    external=True,
                )
                folds = _load_fold_metrics(
                    (external_suite,),
                    experiment,
                    external=True,
                )
                rows.append(
                    {
                        "domain": "jackson",
                        "target": target,
                        "tissue": "breast",
                        "training": source,
                        "model": model,
                        "fold_macro_f1": float(folds["macro_f1"].mean()),
                        "fold_macro_f1_std": float(
                            folds["macro_f1"].std(ddof=1)
                        ),
                        "patient_macro_f1": _macro_f1(
                            predictions["actual_grade"].astype(str).to_numpy(),
                            predictions["predicted_grade"].astype(str).to_numpy(),
                            np.unique(
                                np.concatenate(
                                    [
                                        predictions["actual_grade"]
                                        .astype(str)
                                        .to_numpy(),
                                        predictions["predicted_grade"]
                                        .astype(str)
                                        .to_numpy(),
                                    ]
                                )
                            ),
                        ),
                        "n_patients": int(len(predictions)),
                    }
                )
    return pd.DataFrame(rows)


def plot_forest(transfer: pd.DataFrame, path: Path) -> None:
    primary = transfer[transfer["metric"] == "macro_f1"].copy()
    domains = (
        ("danenberg", "internal", "Breast OOF"),
        ("cords", "internal", "Lung OOF"),
        ("breast", "jackson", "Jackson external"),
    )
    figure, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    effect_values = np.concatenate(
        [
            primary["patient_delta"].to_numpy(dtype=float),
            primary["patient_ci95_low"].to_numpy(dtype=float),
            primary["patient_ci95_high"].to_numpy(dtype=float),
        ]
    )
    effect_values = effect_values[np.isfinite(effect_values)]
    effect_min = float(effect_values.min()) if effect_values.size else -0.1
    effect_max = float(effect_values.max()) if effect_values.size else 0.1
    span = max(effect_max - effect_min, 0.05)
    x_limits = (effect_min - 0.25 * span, effect_max + 0.25 * span)
    for row_index, target in enumerate(TARGETS):
        for column_index, (tissue, domain, label) in enumerate(domains):
            axis = axes[row_index, column_index]
            subset = primary[
                (primary["target"] == target)
                & (primary["domain"] == domain)
                & (primary["tissue"] == tissue)
            ]
            y_positions = np.arange(len(subset))
            for y, row in zip(y_positions, subset.itertuples(index=False)):
                color = MODEL_COLORS[row.model]
                axis.errorbar(
                    [row.patient_delta],
                    [y],
                    xerr=np.asarray(
                        [
                            [row.patient_delta - row.patient_ci95_low],
                            [row.patient_ci95_high - row.patient_delta],
                        ]
                    ),
                    fmt="o",
                    color=color,
                    capsize=3,
                )
                axis.text(
                    row.patient_ci95_high + 0.004,
                    y,
                    f"p={row.patient_p_global_holm:.3f}",
                    va="center",
                    fontsize=7,
                )
            axis.axvline(0, color="#546e7a", linewidth=1)
            axis.set_xlim(*x_limits)
            axis.set_yticks(y_positions)
            axis.set_yticklabels(
                [MODEL_LABELS[value] for value in subset["model"]],
                fontsize=8,
            )
            axis.invert_yaxis()
            axis.set_title(f"{target} Grade — {label}")
            axis.grid(axis="x", alpha=0.25)
    for axis in axes[-1, :]:
        axis.set_xlabel("Pooled minus tissue-only Macro-F1")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_heatmap(summary: pd.DataFrame, path: Path) -> None:
    columns = (
        ("internal", "danenberg", "local", "Breast only"),
        ("internal", "danenberg", "pooled", "Pooled on breast"),
        ("internal", "cords", "local", "Lung only"),
        ("internal", "cords", "pooled", "Pooled on lung"),
        ("jackson", "breast", "danenberg", "Jackson: breast-only"),
        ("jackson", "breast", "pooled", "Jackson: breast+lung"),
    )
    model_order = (
        "gated_abmil",
        "gated_abmil_multitask",
        "flat",
        "shared",
        "shared_known_tissue",
        "conditional",
    )
    color_min = float(summary["fold_macro_f1"].min())
    color_max = float(summary["fold_macro_f1"].max())
    figure, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for axis, target in zip(axes, TARGETS):
        matrix = np.full((len(model_order), len(columns)), np.nan)
        for row_index, model in enumerate(model_order):
            for column_index, (
                domain,
                tissue,
                training,
                _label,
            ) in enumerate(columns):
                subset = summary[
                    (summary["domain"] == domain)
                    & (summary["target"] == target)
                    & (summary["tissue"] == tissue)
                    & (summary["training"] == training)
                    & (summary["model"] == model)
                ]
                if not subset.empty:
                    matrix[row_index, column_index] = float(
                        subset.iloc[0]["fold_macro_f1"]
                    )
        image = axis.imshow(
            matrix,
            cmap="YlGnBu",
            vmin=color_min,
            vmax=color_max,
            aspect="auto",
        )
        for row_index in range(matrix.shape[0]):
            for column_index in range(matrix.shape[1]):
                value = matrix[row_index, column_index]
                if np.isfinite(value):
                    axis.text(
                        column_index,
                        row_index,
                        f"{value:.3f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if value > np.nanmedian(matrix) else "black",
                    )
        axis.set_xticks(range(len(columns)))
        axis.set_xticklabels(
            [column[3] for column in columns],
            rotation=30,
            ha="right",
            fontsize=8,
        )
        axis.set_yticks(range(len(model_order)))
        axis.set_yticklabels(
            [MODEL_LABELS[model] for model in model_order],
            fontsize=9,
        )
        axis.set_title(f"{target} Grade: fold-mean Macro-F1")
    figure.colorbar(image, ax=axes, shrink=0.7, label="Macro-F1")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--internal-suite",
        type=Path,
        default=Path("clinical_benchmark/results/edoctor_suite"),
    )
    parser.add_argument(
        "--control-suite",
        type=Path,
        default=Path(
            "clinical_benchmark/results/edoctor_grade_control_aligned"
        ),
    )
    parser.add_argument(
        "--external-suite",
        type=Path,
        default=Path("clinical_benchmark/results/edoctor_crossdomain"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "clinical_benchmark/results/edoctor_full_matrix_analysis"
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    transfer = build_transfer_table(
        internal_suite=args.internal_suite,
        control_suite=args.control_suite,
        external_suite=args.external_suite,
        seed=args.seed,
    )
    summary = build_model_summary(
        internal_suite=args.internal_suite,
        control_suite=args.control_suite,
        external_suite=args.external_suite,
    )
    _atomic_csv(transfer, args.output_dir / "transfer_effects.csv")
    _atomic_csv(summary, args.output_dir / "model_summary.csv")
    plot_forest(
        transfer,
        args.output_dir / "macro_f1_transfer_forest.png",
    )
    plot_heatmap(
        summary,
        args.output_dir / "macro_f1_heatmap.png",
    )


if __name__ == "__main__":
    main()
