#!/usr/bin/env python3
"""Analyze the complete 2x2 Danenberg Grade experiment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

_RESULTS_DIR = Path(__file__).resolve().parent
if str(_RESULTS_DIR) not in sys.path:
    sys.path.insert(0, str(_RESULTS_DIR))

import analyze_limited_results as base
from clinical_benchmark.metrics import compute_metrics


MODEL_LABELS = {
    "frozen_nine": "Frozen, nine crops",
    "fine_nine": "Fine-tuned, nine crops",
    "frozen_full": "Frozen, all crops",
    "fine_full": "Fine-tuned, all crops",
}
CONTRASTS = {
    "fine_minus_frozen_nine": ("fine_nine", "frozen_nine"),
    "fine_minus_frozen_full": ("fine_full", "frozen_full"),
    "full_minus_nine_frozen": ("frozen_full", "frozen_nine"),
    "full_minus_nine_fine": ("fine_full", "fine_nine"),
}
METRICS = ("accuracy", "macro_f1", "auc", "average_precision")
PRIMARY_METRICS = ("macro_f1", "auc", "average_precision")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frozen-nine",
        type=Path,
        required=True,
        help="Task directory for frozen nine-crop Danenberg Grade.",
    )
    parser.add_argument(
        "--fine-nine",
        type=Path,
        required=True,
        help="Task directory for fine-tuned nine-crop Danenberg Grade.",
    )
    parser.add_argument(
        "--frozen-full",
        type=Path,
        required=True,
        help="Task directory for frozen all-crop Danenberg Grade.",
    )
    parser.add_argument(
        "--fine-full",
        type=Path,
        required=True,
        help="Task directory for fine-tuned all-crop Danenberg Grade.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_RESULTS_DIR / "analysis_grade_factorial_20261129",
    )
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--permutations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261129)
    return parser.parse_args()


def _model_paths(args: argparse.Namespace) -> dict[str, Path]:
    return {
        "frozen_nine": args.frozen_nine.expanduser().resolve(),
        "fine_nine": args.fine_nine.expanduser().resolve(),
        "frozen_full": args.frozen_full.expanduser().resolve(),
        "fine_full": args.fine_full.expanduser().resolve(),
    }


def _align_models(
    model_paths: dict[str, Path],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    frames = {
        model: base._load_oof(path / "oof_predictions.csv")
        for model, path in model_paths.items()
    }
    columns = base._logit_columns(frames["frozen_nine"])
    for model, frame in frames.items():
        if base._logit_columns(frame) != columns:
            raise ValueError(f"Class mismatch for {model}")
    reference = frames["frozen_nine"][["sample_id", "label"]]
    for model, frame in frames.items():
        ids = frame["sample_id"].sort_values().to_numpy()
        ref_ids = reference["sample_id"].sort_values().to_numpy()
        if not np.array_equal(ids, ref_ids):
            raise ValueError(f"Patient mismatch for {model}")
    labels = reference.sort_values("sample_id")["label"].to_numpy(dtype=int)
    logits = {
        model: frame.sort_values("sample_id")[columns].to_numpy(dtype=float)
        for model, frame in frames.items()
    }
    return labels, logits


def _cell_metrics(
    labels: np.ndarray,
    logits: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    return {
        model: compute_metrics(labels, values, 3)
        for model, values in logits.items()
    }


def _contrasts(metrics: dict[str, dict[str, float]]) -> dict[str, float]:
    values: dict[str, float] = {}
    for name, (left, right) in CONTRASTS.items():
        for metric in PRIMARY_METRICS:
            values[f"{name}:{metric}"] = (
                metrics[left][metric] - metrics[right][metric]
            )
    for metric in PRIMARY_METRICS:
        values[f"interaction:{metric}"] = (
            metrics["fine_full"][metric]
            - metrics["frozen_full"][metric]
            - metrics["fine_nine"][metric]
            + metrics["frozen_nine"][metric]
        )
    return values


def _patient_inference(
    labels: np.ndarray,
    logits: dict[str, np.ndarray],
    bootstrap: int,
    permutations: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    observed = _cell_metrics(labels, logits)
    observed_contrasts = _contrasts(observed)
    boot_rows = {name: [] for name in observed_contrasts}
    cell_boot = {
        model: {metric: [] for metric in PRIMARY_METRICS}
        for model in logits
    }
    for _ in range(bootstrap):
        indices = base._stratified_indices(labels, rng)
        sampled_labels = labels[indices]
        sampled_logits = {
            model: values[indices] for model, values in logits.items()
        }
        sampled_metrics = _cell_metrics(sampled_labels, sampled_logits)
        for name, value in _contrasts(sampled_metrics).items():
            boot_rows[name].append(value)
        for model, metrics in sampled_metrics.items():
            for metric in PRIMARY_METRICS:
                cell_boot[model][metric].append(metrics[metric])

    contrast_rows: list[dict[str, object]] = []
    for full_name, values in boot_rows.items():
        name, metric = full_name.split(":", 1)
        contrast_rows.append(
            {
                "contrast": name,
                "metric": metric,
                "estimate": observed_contrasts[full_name],
                "bootstrap_ci95_low": float(np.percentile(values, 2.5)),
                "bootstrap_ci95_high": float(np.percentile(values, 97.5)),
            }
        )

    permutation_rows: list[dict[str, object]] = []
    for contrast, (left, right) in CONTRASTS.items():
        left_logits = logits[left]
        right_logits = logits[right]
        permutation_values = {metric: [] for metric in PRIMARY_METRICS}
        for _ in range(permutations):
            swap = rng.random(len(labels)) < 0.5
            permuted_left = np.where(swap[:, None], right_logits, left_logits)
            permuted_right = np.where(swap[:, None], left_logits, right_logits)
            left_metrics = compute_metrics(labels, permuted_left, 3)
            right_metrics = compute_metrics(labels, permuted_right, 3)
            for metric in PRIMARY_METRICS:
                permutation_values[metric].append(
                    left_metrics[metric] - right_metrics[metric]
                )
        for metric in PRIMARY_METRICS:
            observed_value = (
                observed[left][metric] - observed[right][metric]
            )
            permutation_array = np.asarray(
                permutation_values[metric], dtype=float
            )
            p_value = (
                np.sum(
                    np.abs(permutation_array)
                    >= abs(observed_value)
                )
                + 1
            ) / (len(permutation_array) + 1)
            permutation_rows.append(
                {
                    "contrast": contrast,
                    "metric": metric,
                    "estimate": observed_value,
                    "permutation_p": float(p_value),
                }
            )
    contrast_frame = pd.DataFrame(contrast_rows).merge(
        pd.DataFrame(permutation_rows),
        on=["contrast", "metric", "estimate"],
        how="left",
    )
    cell_rows: list[dict[str, object]] = []
    for model, metrics in observed.items():
        for metric in PRIMARY_METRICS:
            cell_rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "estimate": metrics[metric],
                    "bootstrap_ci95_low": float(
                        np.percentile(cell_boot[model][metric], 2.5)
                    ),
                    "bootstrap_ci95_high": float(
                        np.percentile(cell_boot[model][metric], 97.5)
                    ),
                }
            )
    return contrast_frame, pd.DataFrame(cell_rows)


def _fold_table(model_paths: dict[str, Path]) -> pd.DataFrame:
    task_metrics = {}
    for model, path in model_paths.items():
        frame = pd.read_csv(path.parent / "fold_metrics.csv")
        frame = frame[
            (frame["dataset"] == "danenberg")
            & (frame["feature"] == "Grade")
        ][["fold", *METRICS]].copy()
        task_metrics[model] = frame
    rows: list[dict[str, object]] = []
    for name in model_paths:
        for metric in PRIMARY_METRICS:
            values = task_metrics[name][metric]
            rows.append(
                {
                    "row_type": "cell",
                    "name": name,
                    "metric": metric,
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),
                    "n_folds": int(len(values)),
                }
            )
    for contrast, (left, right) in CONTRASTS.items():
        for metric in PRIMARY_METRICS:
            delta = (
                task_metrics[left][metric].reset_index(drop=True)
                - task_metrics[right][metric].reset_index(drop=True)
            )
            test = stats.ttest_1samp(delta, 0.0)
            low, high = stats.t.interval(
                0.95,
                len(delta) - 1,
                loc=float(delta.mean()),
                scale=float(delta.std(ddof=1) / np.sqrt(len(delta))),
            )
            rows.append(
                {
                    "row_type": "contrast",
                    "name": contrast,
                    "metric": metric,
                    "mean": float(delta.mean()),
                    "std": float(delta.std(ddof=1)),
                    "n_folds": int(len(delta)),
                    "ci95_low": float(low),
                    "ci95_high": float(high),
                    "paired_t_p": float(test.pvalue),
                    "wins": int((delta > 0).sum()),
                }
            )
    for metric in PRIMARY_METRICS:
        interaction = (
            task_metrics["fine_full"][metric].reset_index(drop=True)
            - task_metrics["frozen_full"][metric].reset_index(drop=True)
            - task_metrics["fine_nine"][metric].reset_index(drop=True)
            + task_metrics["frozen_nine"][metric].reset_index(drop=True)
        )
        test = stats.ttest_1samp(interaction, 0.0)
        low, high = stats.t.interval(
            0.95,
            len(interaction) - 1,
            loc=float(interaction.mean()),
            scale=float(interaction.std(ddof=1) / np.sqrt(len(interaction))),
        )
        rows.append(
            {
                "row_type": "interaction",
                "name": "interaction",
                "metric": metric,
                "mean": float(interaction.mean()),
                "std": float(interaction.std(ddof=1)),
                "n_folds": int(len(interaction)),
                "ci95_low": float(low),
                "ci95_high": float(high),
                "paired_t_p": float(test.pvalue),
                "wins": int((interaction > 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def _plot(
    cell_table: pd.DataFrame,
    output: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 14,
            "axes.titlesize": 16,
            "axes.labelsize": 14,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 14,
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for axis, metric in zip(axes, ("macro_f1", "auc")):
        for mode, colour in (("frozen", "#2a6fbb"), ("fine", "#c44e52")):
            labels = ["nine", "full"]
            values = []
            lows = []
            highs = []
            for regime in labels:
                row = cell_table[
                    (cell_table["model"] == f"{mode}_{regime}")
                    & (cell_table["metric"] == metric)
                ].iloc[0]
                values.append(float(row["estimate"]))
                lows.append(float(row["bootstrap_ci95_low"]))
                highs.append(float(row["bootstrap_ci95_high"]))
            axis.errorbar(
                [0, 1],
                values,
                yerr=[
                    np.asarray(values) - np.asarray(lows),
                    np.asarray(highs) - np.asarray(values),
                ],
                marker="o",
                capsize=4,
                color=colour,
                label="Frozen" if mode == "frozen" else "Fine-tuned",
            )
        axis.set_xticks([0, 1])
        axis.set_xticklabels(["Central nine", "All crops"])
        axis.set_ylabel("Macro-F1" if metric == "macro_f1" else "AUROC")
        axis.set_title(
            "Danenberg Grade: " + ("macro-F1" if metric == "macro_f1" else "AUROC")
        )
        axis.grid(alpha=0.2)
    axes[0].legend(frameon=False)
    figure.suptitle(
        "Adaptation-by-crop-budget factorial experiment",
        weight="bold",
        fontsize=16,
    )
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def _write_report(
    output: Path,
    cells: pd.DataFrame,
    contrasts: pd.DataFrame,
    folds: pd.DataFrame,
    model_paths: dict[str, Path],
) -> None:
    lines = [
        "# Danenberg Grade factorial analysis",
        "",
        "All four cells use the same 692 patients and five outer folds.",
        "",
        "## Cell estimates",
        "",
        "| Model | Macro-F1 [95% CI] | AUROC [95% CI] | AP [95% CI] |",
        "|---|---:|---:|---:|",
    ]
    for model in model_paths:
        values = {}
        for metric in PRIMARY_METRICS:
            row = cells[
                (cells["model"] == model) & (cells["metric"] == metric)
            ].iloc[0]
            values[metric] = (
                f"{row['estimate']:.3f} "
                f"[{row['bootstrap_ci95_low']:.3f}, "
                f"{row['bootstrap_ci95_high']:.3f}]"
            )
        lines.append(
            f"| {MODEL_LABELS[model]} | {values['macro_f1']} | "
            f"{values['auc']} | {values['average_precision']} |"
        )
    lines.extend(
        [
            "",
            "## Patient-level contrasts",
            "",
            "| Contrast | Metric | Difference | 95% CI | permutation p |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in contrasts.itertuples(index=False):
        lines.append(
            f"| {row.contrast} | {row.metric} | {row.estimate:+.3f} | "
            f"[{row.bootstrap_ci95_low:+.3f}, "
            f"{row.bootstrap_ci95_high:+.3f}] | {row.permutation_p:.4f} |"
        )
    interactions = folds[folds["row_type"] == "interaction"]
    lines.extend(
        [
            "",
            "## Fold-level interaction checks",
            "",
            "| Metric | Interaction | 95% t CI | paired t p | wins |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in interactions.itertuples(index=False):
        lines.append(
            f"| {row.metric} | {row.mean:+.3f} | "
            f"[{row.ci95_low:+.3f}, {row.ci95_high:+.3f}] | "
            f"{row.paired_t_p:.4f} | {row.wins}/5 |"
        )
    lines.extend(
        [
            "",
            "The interaction is defined as the fine-tuning effect under all "
            "crops minus the fine-tuning effect under nine crops. Patient-level "
            "intervals use 5000 stratified bootstrap replicates. Fold-level "
            "interaction p-values are descriptive because folds share training "
            "patients.",
            "",
        ]
    )
    (output / "analysis_report.md").write_text("\n".join(lines))


def main() -> int:
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_paths = _model_paths(args)
    labels, logits = _align_models(model_paths)
    contrasts, cells = _patient_inference(
        labels,
        logits,
        args.bootstrap,
        args.permutations,
        args.seed,
    )
    folds = _fold_table(model_paths)
    contrasts.to_csv(args.output_dir / "patient_contrasts.csv", index=False)
    cells.to_csv(args.output_dir / "cell_estimates.csv", index=False)
    folds.to_csv(args.output_dir / "fold_and_interaction_metrics.csv", index=False)
    _plot(cells, args.output_dir / "grade_2x2_macro_f1_auc")
    _write_report(args.output_dir, cells, contrasts, folds, model_paths)
    print(f"Grade factorial analysis written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
