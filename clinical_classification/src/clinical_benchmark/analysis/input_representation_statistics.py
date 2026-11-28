#!/usr/bin/env python3
"""Paired fold-level statistics for the input-representation comparison."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats

from clinical_benchmark.analysis.plot_input_triplets import (
    INPUT_BY_ID,
    METRICS,
    load_input_triplets,
)


PAIRWISE_COMPARISONS = (
    ("embeddings", "handcrafted"),
    ("joined", "embeddings"),
    ("joined", "handcrafted"),
)


def _rank_biserial(values: np.ndarray) -> float:
    nonzero = values[~np.isclose(values, 0.0)]
    if len(nonzero) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nonzero))
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    denominator = positive + negative
    return (positive - negative) / denominator if denominator else 0.0


def _holm_adjust(values: Iterable[float]) -> list[float]:
    pvalues = np.asarray(list(values), dtype=float)
    adjusted = np.full_like(pvalues, np.nan)
    finite_indices = np.flatnonzero(np.isfinite(pvalues))
    if len(finite_indices) == 0:
        return adjusted.tolist()

    order = finite_indices[np.argsort(pvalues[finite_indices], kind="stable")]
    running = 0.0
    total = len(order)
    for rank, index in enumerate(order):
        candidate = min(1.0, (total - rank) * float(pvalues[index]))
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted.tolist()


def _holm_within(
    frame: pd.DataFrame,
    group_columns: list[str],
    output_column: str,
) -> None:
    frame[output_column] = np.nan
    for _keys, indices in frame.groupby(
        group_columns,
        observed=True,
        sort=False,
    ).groups.items():
        locations = frame.index.get_indexer(indices)
        frame.loc[indices, output_column] = _holm_adjust(
            frame.loc[indices, "p_value"]
        )
        del locations


def paired_fold_comparisons(fold_frame: pd.DataFrame) -> pd.DataFrame:
    """Run paired Wilcoxon tests on identical outer folds."""

    rows: list[dict[str, object]] = []
    tasks = (
        fold_frame[["dataset", "feature"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    for dataset, feature in tasks:
        task_frame = fold_frame[
            fold_frame["dataset"].eq(dataset)
            & fold_frame["feature"].eq(feature)
        ]
        for metric, _label in METRICS:
            pivot = task_frame.pivot(
                index="fold",
                columns="input",
                values=metric,
            )
            for input_a, input_b in PAIRWISE_COMPARISONS:
                paired = pivot[[input_a, input_b]].dropna()
                values_a = paired[input_a].to_numpy(dtype=float)
                values_b = paired[input_b].to_numpy(dtype=float)
                differences = values_a - values_b
                non_zero = differences[~np.isclose(differences, 0.0)]
                if len(non_zero) == 0:
                    p_value = 1.0
                elif len(non_zero) < 2:
                    p_value = 1.0
                else:
                    p_value = float(
                        stats.wilcoxon(
                            values_a,
                            values_b,
                            zero_method="wilcox",
                            alternative="two-sided",
                            method="auto",
                        ).pvalue
                    )

                mean_delta = (
                    float(np.mean(differences)) if len(differences) else np.nan
                )
                if len(differences) > 1:
                    standard_error = float(
                        np.std(differences, ddof=1)
                        / np.sqrt(len(differences))
                    )
                    critical = float(
                        stats.t.ppf(
                            0.975,
                            df=len(differences) - 1,
                        )
                    )
                    ci_low = mean_delta - critical * standard_error
                    ci_high = mean_delta + critical * standard_error
                else:
                    ci_low = ci_high = np.nan

                rows.append(
                    {
                        "dataset": dataset,
                        "feature": feature,
                        "metric": metric,
                        "input_a": input_a,
                        "input_b": input_b,
                        "input_a_label": INPUT_BY_ID[input_a].label,
                        "input_b_label": INPUT_BY_ID[input_b].label,
                        "n_pairs": len(differences),
                        "mean_a": float(np.mean(values_a)),
                        "mean_b": float(np.mean(values_b)),
                        "mean_delta_a_minus_b": mean_delta,
                        "delta_ci95_low": ci_low,
                        "delta_ci95_high": ci_high,
                        "fold_wins": int(np.sum(differences > 0)),
                        "fold_ties": int(np.isclose(differences, 0.0).sum()),
                        "fold_losses": int(np.sum(differences < 0)),
                        "rank_biserial": _rank_biserial(differences),
                        "p_value": p_value,
                    }
                )

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    _holm_within(
        result,
        ["dataset", "feature", "metric"],
        "p_holm_within_task_metric",
    )

    result["p_holm_primary_macro_f1"] = np.nan
    primary = result["metric"].eq("macro_f1")
    result.loc[primary, "p_holm_primary_macro_f1"] = _holm_adjust(
        result.loc[primary, "p_value"]
    )
    result["significant_holm_0_05"] = (
        result["p_holm_within_task_metric"] < 0.05
    )
    return result.sort_values(
        ["dataset", "feature", "metric", "input_a", "input_b"],
        kind="stable",
    ).reset_index(drop=True)


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description=(
            "Compute paired Wilcoxon comparisons between handcrafted, frozen "
            "embedding, and joined-input logistic regression runs."
        )
    )
    parser.add_argument(
        "--fold-metrics",
        type=Path,
        default=(
            root
            / "clinical_benchmark/classical/results/full/"
            "603_Conv_input_triplets/"
            "fold_metrics.csv"
        ),
        help="fold_metrics.csv or a result directory containing it.",
    )
    parser.add_argument("--model", default="logistic_l2")
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            root
            / "clinical_benchmark/analysis/tables/"
            "input_triplets_logistic_l2_statistics.csv"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = _parse_args(argv)
    fold_frame = load_input_triplets(args.fold_metrics, model=args.model)
    statistics = paired_fold_comparisons(fold_frame)
    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    statistics.to_csv(output_path, index=False)
    print(f"Statistics: {output_path}")


if __name__ == "__main__":
    main()
