#!/usr/bin/env python3
"""Fast paired fold-level tests for the frozen backbone comparison."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


METRICS = ("accuracy", "macro_f1", "auc", "average_precision")
EXPERIMENTS = {
    "603_Conv_abmil": "Conv_ABMIL",
    "603_Conv_logreg": "Conv_LogReg",
    "610_ViT_abmil": "ViT_ABMIL",
    "610_ViT_logreg": "ViT_LogReg",
    "614_Swin_abmil": "Swin_ABMIL",
    "614_Swin_logreg": "Swin_LogReg",
}
COMPARISONS = {
    "ViT_minus_Conv_ABMIL": ("610_ViT_abmil", "603_Conv_abmil"),
    "Swin_minus_Conv_ABMIL": ("614_Swin_abmil", "603_Conv_abmil"),
    "ViT_minus_Swin_ABMIL": ("610_ViT_abmil", "614_Swin_abmil"),
    "ViT_minus_Conv_LogReg": ("610_ViT_logreg", "603_Conv_logreg"),
    "Swin_minus_Conv_LogReg": ("614_Swin_logreg", "603_Conv_logreg"),
    "ViT_minus_Swin_LogReg": ("610_ViT_logreg", "614_Swin_logreg"),
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        required=True,
        help="Directory containing the six backbone experiment directories.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory. Defaults to an analysis directory inside the results root.",
    )
    return parser.parse_args()


def _load_metrics(experiment: str, results_root: Path) -> pd.DataFrame:
    path = results_root / experiment / "frozen" / "fold_metrics.csv"
    frame = pd.read_csv(path)
    required = {"dataset", "feature", "fold", *METRICS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} lacks columns: {sorted(missing)}")
    return frame


def _holm(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def _random_effects(values: np.ndarray, variances: np.ndarray) -> dict[str, float]:
    valid = np.isfinite(values) & np.isfinite(variances) & (variances > 0)
    values = values[valid]
    variances = variances[valid]
    if len(values) == 0:
        return {
            "n_endpoints": 0,
            "pooled_delta": np.nan,
            "ci95_low": np.nan,
            "ci95_high": np.nan,
            "p_value": np.nan,
            "i2": np.nan,
        }
    weights = 1.0 / variances
    fixed = float(np.sum(weights * values) / weights.sum())
    q = float(np.sum(weights * (values - fixed) ** 2))
    degrees = len(values) - 1
    c = float(weights.sum() - np.sum(weights**2) / weights.sum())
    tau2 = max(0.0, (q - degrees) / c) if degrees > 0 and c > 0 else 0.0
    random_weights = 1.0 / (variances + tau2)
    pooled = float(np.sum(random_weights * values) / random_weights.sum())
    standard_error = math.sqrt(1.0 / random_weights.sum())
    low, high = stats.norm.interval(0.95, loc=pooled, scale=standard_error)
    p = float(2.0 * stats.norm.sf(abs(pooled / standard_error)))
    i2 = max(0.0, (q - degrees) / q) * 100.0 if q > 0 else 0.0
    return {
        "n_endpoints": len(values),
        "pooled_delta": pooled,
        "ci95_low": float(low),
        "ci95_high": float(high),
        "p_value": p,
        "i2": i2,
    }


def main() -> int:
    args = _parse_args()
    results_root = args.results_root.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else results_root / "analysis_backbone_folds"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        experiment: _load_metrics(experiment, results_root)
        for experiment in EXPERIMENTS
    }
    rows: list[dict[str, object]] = []
    for comparison, (left_name, right_name) in COMPARISONS.items():
        left = metrics[left_name]
        right = metrics[right_name]
        tasks = sorted(
            set(zip(left["dataset"], left["feature"]))
            & set(zip(right["dataset"], right["feature"]))
        )
        for dataset, feature in tasks:
            left_task = left[
                (left["dataset"] == dataset) & (left["feature"] == feature)
            ]
            right_task = right[
                (right["dataset"] == dataset) & (right["feature"] == feature)
            ]
            paired = left_task[["fold", *METRICS]].merge(
                right_task[["fold", *METRICS]],
                on="fold",
                suffixes=("_left", "_right"),
                validate="one_to_one",
            )
            for metric in METRICS:
                delta = (
                    paired[f"{metric}_left"] - paired[f"{metric}_right"]
                ).dropna()
                n = len(delta)
                mean = float(delta.mean())
                standard_deviation = float(delta.std(ddof=1))
                standard_error = standard_deviation / math.sqrt(n)
                low, high = stats.t.interval(
                    0.95,
                    n - 1,
                    loc=mean,
                    scale=standard_error,
                )
                paired_t = stats.ttest_rel(
                    paired[f"{metric}_left"],
                    paired[f"{metric}_right"],
                )
                nonzero = delta[delta != 0]
                wilcoxon_p = (
                    float(
                        stats.wilcoxon(
                            nonzero,
                            alternative="two-sided",
                        ).pvalue
                    )
                    if len(nonzero)
                    else 1.0
                )
                rows.append(
                    {
                        "comparison": comparison,
                        "left_experiment": left_name,
                        "right_experiment": right_name,
                        "dataset": dataset,
                        "feature": feature,
                        "metric": metric,
                        "n_folds": n,
                        "mean_delta": mean,
                        "std_delta": standard_deviation,
                        "se_delta": standard_error,
                        "ci95_low": float(low),
                        "ci95_high": float(high),
                        "paired_t_p": float(paired_t.pvalue),
                        "wilcoxon_p": wilcoxon_p,
                        "wins": int((delta > 0).sum()),
                        "ties": int((delta == 0).sum()),
                    }
                )
    endpoint = pd.DataFrame(rows)
    endpoint["holm_t_p"] = np.nan
    for _, group in endpoint.groupby(["comparison", "metric"], sort=False):
        endpoint.loc[group.index, "holm_t_p"] = _holm(
            group["paired_t_p"].to_numpy(dtype=float)
        )
    endpoint.to_csv(output_dir / "paired_fold_tests.csv", index=False)

    overall_rows: list[dict[str, object]] = []
    for (comparison, metric), group in endpoint.groupby(
        ["comparison", "metric"], sort=False
    ):
        effect = _random_effects(
            group["mean_delta"].to_numpy(dtype=float),
            group["se_delta"].to_numpy(dtype=float) ** 2,
        )
        overall_rows.append(
            {
                "comparison": comparison,
                "metric": metric,
                **effect,
            }
        )
    overall = pd.DataFrame(overall_rows)
    overall.to_csv(output_dir / "overall_meta_analysis.csv", index=False)

    lines = [
        "# Frozen backbone paired fold analysis",
        "",
        "The analysis uses the ten paired outer folds from each existing "
        "full-input frozen experiment. Positive differences favour the first "
        "model in the comparison. Holm correction is applied across the seven "
        "endpoints within each comparison and metric.",
        "",
        "## Overall effects",
        "",
        "| Comparison | Metric | Pooled difference | 95% CI | p | I² |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in overall.itertuples(index=False):
        lines.append(
            f"| {row.comparison} | {row.metric} | "
            f"{row.pooled_delta:+.4f} | "
            f"[{row.ci95_low:+.4f}, {row.ci95_high:+.4f}] | "
            f"{row.p_value:.4f} | {row.i2:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## Endpoint effects after Holm correction",
            "",
            "| Comparison | Endpoint | Metric | Mean Δ [95% CI] | Holm p | Wins |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    significant = endpoint[endpoint["holm_t_p"] < 0.05]
    if significant.empty:
        lines.append("| None | - | - | - | - | - |")
    else:
        for row in significant.itertuples(index=False):
            lines.append(
                f"| {row.comparison} | {row.dataset} / {row.feature} | "
                f"{row.metric} | {row.mean_delta:+.4f} "
                f"[{row.ci95_low:+.4f}, {row.ci95_high:+.4f}] | "
                f"{row.holm_t_p:.4f} | {row.wins}/{row.n_folds} |"
            )
    lines.extend(
        [
            "",
            "Fold-level p-values are descriptive because outer training sets "
            "overlap and fold estimates are correlated. The analysis directly "
            "addresses the paired ten-fold evidence behind backbone selection.",
            "",
        ]
    )
    (output_dir / "analysis_report.md").write_text("\n".join(lines))
    print(f"Fast backbone analysis written to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
