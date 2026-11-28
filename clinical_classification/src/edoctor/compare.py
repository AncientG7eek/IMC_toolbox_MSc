"""Fold-paired internal comparisons for the EDoctor experiment suite."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from clinical_benchmark.engine import _paired_delta_statistics


SCOPES = {
    "binary": {
        "all": {
            "flat": "603_Conv_edoctor_flat_binary",
            "shared": "603_Conv_edoctor_cross_shared_binary",
            "conditional": "603_Conv_edoctor_cross_conditional_binary",
        },
        "danenberg": {
            "flat": "603_Conv_edoctor_danenberg_flat_binary",
            "shared": "603_Conv_edoctor_danenberg_shared_binary",
            "conditional": "603_Conv_edoctor_danenberg_conditional_binary",
        },
        "cords": {
            "flat": "603_Conv_edoctor_cords_flat_binary",
            "shared": "603_Conv_edoctor_cords_shared_binary",
            "conditional": "603_Conv_edoctor_cords_conditional_binary",
        },
    },
    "grade3": {
        "all": {
            "flat": "603_Conv_edoctor_cross_flat_grade3",
            "shared": "603_Conv_edoctor_cross_shared_grade3",
            "conditional": "603_Conv_edoctor_cross_conditional_grade3",
        },
        "danenberg": {
            "flat": "603_Conv_edoctor_danenberg_flat_grade3",
            "shared": "603_Conv_edoctor_danenberg_shared_grade3",
            "conditional": "603_Conv_edoctor_danenberg_conditional_grade3",
        },
        "cords": {
            "flat": "603_Conv_edoctor_cords_flat_grade3",
            "shared": "603_Conv_edoctor_cords_shared_grade3",
            "conditional": "603_Conv_edoctor_cords_conditional_grade3",
        },
    },
}

PAIRS = (
    ("flat", "shared"),
    ("flat", "conditional"),
    ("shared", "conditional"),
)
METRICS = ("accuracy", "macro_f1", "auc", "average_precision")


def holm_adjust(p_values: list[float]) -> np.ndarray:
    """Holm-Bonferroni adjustment for a pre-specified contrast family."""

    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    m = len(values)
    for rank, index in enumerate(order):
        candidate = min(1.0, (m - rank) * values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def _load_fold_metrics(suite_root: Path, experiment: str) -> pd.DataFrame:
    path = suite_root / "results" / experiment / "frozen" / "fold_metrics.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}-",
        suffix=".csv",
        dir=path.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        frame.to_csv(temporary_path, index=False)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def build_internal_comparison(
    suite_root: Path,
    seed: int = 42,
) -> pd.DataFrame:
    rows = []
    for target, scopes in SCOPES.items():
        for scope, experiments in scopes.items():
            loaded = {
                name: _load_fold_metrics(suite_root, experiment)
                for name, experiment in experiments.items()
            }
            for left_name, right_name in PAIRS:
                left = loaded[left_name]
                right = loaded[right_name]
                paired = left.merge(
                    right,
                    on="fold",
                    suffixes=("_left", "_right"),
                )
                if paired.empty:
                    continue
                for metric in METRICS:
                    deltas = (
                        paired[f"{metric}_right"]
                        - paired[f"{metric}_left"]
                    ).dropna()
                    stats = _paired_delta_statistics(deltas.to_numpy(), seed)
                    rows.append(
                        {
                            "target": target,
                            "scope": scope,
                            "comparison": f"{right_name}_minus_{left_name}",
                            "metric": metric,
                            "left_experiment": experiments[left_name],
                            "right_experiment": experiments[right_name],
                            "left_mean": float(paired[f"{metric}_left"].mean()),
                            "right_mean": float(paired[f"{metric}_right"].mean()),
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
        ["target", "scope", "metric"], sort=False
    ):
        adjusted = holm_adjust(group["paired_signflip_p"].tolist())
        result.loc[group.index, "p_value_holm"] = adjusted
    return result


def build_model_summary(suite_root: Path) -> pd.DataFrame:
    """Summarize each model separately before pairwise contrasts."""

    rows = []
    for target, scopes in SCOPES.items():
        for scope, experiments in scopes.items():
            for model, experiment in experiments.items():
                metrics = _load_fold_metrics(suite_root, experiment)
                row = {
                    "target": target,
                    "scope": scope,
                    "model": model,
                    "experiment": experiment,
                    "n_folds": int(len(metrics)),
                }
                for metric in METRICS:
                    row[f"mean_{metric}"] = float(metrics[metric].mean())
                    row[f"std_{metric}"] = float(metrics[metric].std(ddof=1))
                rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite-root",
        type=Path,
        default=Path("clinical_benchmark/results/edoctor_suite"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = args.suite_root / "internal_comparison.csv"
    table = build_internal_comparison(args.suite_root, args.seed)
    _atomic_csv(table, output)
    summary = build_model_summary(args.suite_root)
    _atomic_csv(
        summary,
        args.suite_root / "internal_model_summary.csv",
    )
    print(output)


if __name__ == "__main__":
    main()
