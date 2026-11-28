"""Aggregate and compare Jackson zero-shot EDoctor experiments."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from clinical_benchmark.engine import _paired_delta_statistics

from .compare import _atomic_csv, holm_adjust


TARGETS = ("binary", "grade3")
TRAINING_SCOPES = ("pooled", "danenberg")
MODELS = (
    "gated_abmil",
    "gated_abmil_multitask",
    "flat",
    "shared",
    "shared_known_tissue",
    "conditional",
)
PAIRS = (
    ("flat", "shared"),
    ("flat", "conditional"),
    ("shared", "conditional"),
    ("shared", "shared_known_tissue"),
    ("flat", "gated_abmil"),
    ("gated_abmil", "gated_abmil_multitask"),
    ("shared", "gated_abmil_multitask"),
    ("shared_known_tissue", "gated_abmil_multitask"),
)
COLORS = {
    "gated_abmil": "#546e7a",
    "gated_abmil_multitask": "#26a69a",
    "flat": "#78909c",
    "shared": "#90caf9",
    "shared_known_tissue": "#b39ddb",
    "conditional": "#ce93d8",
}
PLOT_LABELS = {
    "gated_abmil": "ABMIL (Grade)",
    "gated_abmil_multitask": "ABMIL (disease + Grade)",
    "flat": "EDoctor flat",
    "shared": "EDoctor shared",
    "shared_known_tissue": "EDoctor shared, known tissue",
    "conditional": "EDoctor conditional",
}


def _experiment_name(
    training_scope: str,
    target: str,
    model: str,
) -> str:
    prefix = (
        "603_Conv_grade_zeroshot"
        if model.startswith("gated_abmil")
        else "603_Conv_edoctor_zeroshot"
    )
    return f"{prefix}_{training_scope}_{target}_{model}"


def build_summary(root: Path) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        for training_scope in TRAINING_SCOPES:
            for model in MODELS:
                path = (
                    root
                    / "results"
                    / _experiment_name(training_scope, target, model)
                    / "external_model_summary.csv"
                )
                frame = pd.read_csv(path)
                frame["training_scope"] = training_scope
                rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def build_comparison(root: Path) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        for training_scope in TRAINING_SCOPES:
            metrics = {}
            for model in MODELS:
                path = (
                    root
                    / "results"
                    / _experiment_name(training_scope, target, model)
                    / "external_fold_metrics.csv"
                )
                metrics[model] = pd.read_csv(path)
            for left_name, right_name in PAIRS:
                paired = metrics[left_name].merge(
                    metrics[right_name],
                    on="fold",
                    suffixes=("_left", "_right"),
                )
                for metric in (
                    "accuracy",
                    "macro_f1",
                    "auc",
                    "average_precision",
                ):
                    deltas = (
                        paired[f"{metric}_right"] - paired[f"{metric}_left"]
                    ).dropna()
                    stats = _paired_delta_statistics(deltas.to_numpy(), 42)
                    rows.append(
                        {
                            "target": target,
                            "training_scope": training_scope,
                            "comparison": (
                                f"{right_name}_minus_{left_name}"
                            ),
                            "metric": metric,
                            "left_mean": float(
                                paired[f"{metric}_left"].mean()
                            ),
                            "right_mean": float(
                                paired[f"{metric}_right"].mean()
                            ),
                            "delta_mean": stats["delta_mean"],
                            "delta_std": stats["delta_std"],
                            "delta_ci95_low": stats["delta_ci95_low"],
                            "delta_ci95_high": stats["delta_ci95_high"],
                            "paired_signflip_p": stats["paired_signflip_p"],
                            "right_wins": int(stats["finetune_wins"]),
                            "folds": int(stats["folds"]),
                        }
                    )
    result = pd.DataFrame(rows)
    result["p_value_holm"] = np.nan
    for _keys, group in result.groupby(
        ["target", "training_scope", "metric"],
        sort=False,
    ):
        result.loc[group.index, "p_value_holm"] = holm_adjust(
            group["paired_signflip_p"].tolist()
        )
    return result


def build_transfer_comparison(root: Path) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        metrics = {}
        for training_scope in TRAINING_SCOPES:
            for model in MODELS:
                path = (
                    root
                    / "results"
                    / _experiment_name(training_scope, target, model)
                    / "external_fold_metrics.csv"
                )
                metrics[(training_scope, model)] = pd.read_csv(path)
        for model in MODELS:
            pooled = metrics[("pooled", model)]
            breast = metrics[("danenberg", model)]
            paired = pooled.merge(
                breast,
                on="fold",
                suffixes=("_pooled", "_danenberg"),
            )
            for metric in (
                "accuracy",
                "macro_f1",
                "auc",
                "average_precision",
            ):
                deltas = (
                    paired[f"{metric}_pooled"]
                    - paired[f"{metric}_danenberg"]
                ).dropna()
                stats = _paired_delta_statistics(deltas.to_numpy(), 42)
                rows.append(
                    {
                        "target": target,
                        "model": model,
                        "comparison": "pooled_minus_danenberg",
                        "metric": metric,
                        "pooled_mean": float(
                            paired[f"{metric}_pooled"].mean()
                        ),
                        "danenberg_mean": float(
                            paired[f"{metric}_danenberg"].mean()
                        ),
                        "delta_mean": stats["delta_mean"],
                        "delta_std": stats["delta_std"],
                        "delta_ci95_low": stats["delta_ci95_low"],
                        "delta_ci95_high": stats["delta_ci95_high"],
                        "paired_signflip_p": stats["paired_signflip_p"],
                        "pooled_wins": int(stats["finetune_wins"]),
                        "folds": int(stats["folds"]),
                    }
                )
    result = pd.DataFrame(rows)
    result["p_value_holm"] = np.nan
    for _keys, group in result.groupby(["target", "metric"], sort=False):
        result.loc[group.index, "p_value_holm"] = holm_adjust(
            group["paired_signflip_p"].tolist()
        )
    return result


def plot_summary(summary: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(
        len(TARGETS),
        len(TRAINING_SCOPES),
        figsize=(15, 8),
        sharey=True,
    )
    for row_index, target in enumerate(TARGETS):
        for column_index, training_scope in enumerate(TRAINING_SCOPES):
            axis = axes[row_index, column_index]
            subset = summary[
                (summary["target"] == target)
                & (summary["training_scope"] == training_scope)
            ].set_index("variant")
            for index, model in enumerate(MODELS):
                row = subset.loc[model]
                axis.bar(
                    index,
                    row["mean_macro_f1"],
                    yerr=row["std_macro_f1"],
                    capsize=4,
                    color=COLORS[model],
                    edgecolor="#455a64",
                )
                axis.text(
                    index,
                    row["mean_macro_f1"] + row["std_macro_f1"] + 0.01,
                    f"{row['mean_macro_f1']:.3f}",
                    ha="center",
                    fontsize=8,
                )
            axis.set_xticks(range(len(MODELS)))
            axis.set_xticklabels(
                [PLOT_LABELS[model] for model in MODELS],
                rotation=32,
                ha="right",
                fontsize=8,
            )
            scope_label = (
                "Danenberg + CORDS"
                if training_scope == "pooled"
                else "Danenberg only"
            )
            axis.set_title(
                f"Jackson zero-shot: {target} Grade\n{scope_label}"
            )
            axis.set_ylim(0, 1)
            axis.grid(axis="y", alpha=0.25)
    for axis in axes[:, 0]:
        axis.set_ylabel("Mean Macro-F1 ± training-fold SD")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}-", suffix=".png", dir=path.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        figure.savefig(temporary_path, dpi=300, bbox_inches="tight")
        os.replace(temporary_path, path)
    finally:
        plt.close(figure)
        temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite-root",
        type=Path,
        default=Path("clinical_benchmark/results/edoctor_crossdomain"),
    )
    args = parser.parse_args()
    summary = build_summary(args.suite_root)
    _atomic_csv(
        summary,
        args.suite_root / "external_model_summary.csv",
    )
    comparison = build_comparison(args.suite_root)
    _atomic_csv(
        comparison,
        args.suite_root / "external_comparison.csv",
    )
    transfer = build_transfer_comparison(args.suite_root)
    _atomic_csv(
        transfer,
        args.suite_root / "external_transfer_comparison.csv",
    )
    plot_summary(summary, args.suite_root / "external_macro_f1.png")


if __name__ == "__main__":
    main()
