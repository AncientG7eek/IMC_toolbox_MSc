#!/usr/bin/env python3
"""Build an incremental registry of clinical benchmark experiment results.

Each experiment mode writes a ``fold_metrics.csv`` file.  This script discovers
those files, groups their rows by mode/head/dataset/feature, and writes the
mean and sample standard deviation of each metric to ``experiment_registry.csv``.

Existing rows are matched by experiment/mode/head/dataset/feature and replaced
when the source metrics change, so rerunning the script is safe.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Sequence

import pandas as pd

GROUP_COLUMNS = ["mode", "head", "dataset", "feature"]
KEY_COLUMNS = ["experiment", *GROUP_COLUMNS]
METRICS = ["accuracy", "macro_f1", "auc", "average_precision"]
REGISTRY_COLUMNS = [
    "experiment",
    "mode",
    "head",
    "dataset",
    "feature",
    "mean_accuracy",
    "accuracy_std",
    "mean_macro_f1",
    "macro_f1_std",
    "mean_auc",
    "auc_std",
    "mean_average_precision",
    "average_precision_std",
]
AGGREGATE_METRICS = [
    "mean_accuracy",
    "accuracy_std",
    "mean_macro_f1",
    "macro_f1_std",
    "mean_auc",
    "auc_std",
    "mean_average_precision",
    "average_precision_std",
]
AVERAGE_COLUMNS = [f"avg_{column}" for column in AGGREGATE_METRICS]


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    results_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate clinical benchmark fold metrics into an experiment registry."
        )
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=results_dir,
        help=f"Directory containing experiment folders (default: {results_dir}).",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=None,
        help="Registry CSV path (default: <results-dir>/experiment_registry.csv).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Ignore the existing registry and rebuild it from discovered results.",
    )
    parser.add_argument(
        "--summaries-dir",
        type=Path,
        default=None,
        help=(
            "Directory for aggregate ranking CSVs "
            "(default: <results-dir>)."
        ),
    )
    return parser.parse_args(argv)


def _discover_fold_metrics(results_dir: Path) -> list[Path]:
    """Return mode-level fold metric files in experiment/mode directories."""

    paths: list[Path] = []
    for experiment_dir in sorted(results_dir.iterdir()):
        if not experiment_dir.is_dir() or experiment_dir.name.startswith("."):
            continue
        paths.extend(sorted(experiment_dir.glob("*/fold_metrics.csv")))
    return paths


def _aggregate_source(
    metrics_path: Path, experiment: str
) -> pd.DataFrame:
    """Aggregate one mode's fold metrics into registry rows."""

    try:
        fold_metrics = pd.read_csv(metrics_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"{metrics_path} is empty") from exc

    required_columns = [*GROUP_COLUMNS, *METRICS]
    missing_columns = [
        column for column in required_columns if column not in fold_metrics.columns
    ]
    if missing_columns:
        raise ValueError(
            f"{metrics_path} is missing required columns: {', '.join(missing_columns)}"
        )

    values = fold_metrics[[*GROUP_COLUMNS, *METRICS]].copy()
    values[METRICS] = values[METRICS].apply(pd.to_numeric, errors="coerce")
    values = values.dropna(subset=GROUP_COLUMNS)
    if values.empty:
        raise ValueError(f"{metrics_path} contains no usable fold metrics")

    grouped = values.groupby(GROUP_COLUMNS, dropna=False, sort=False)
    aggregated = grouped.size().rename("_n_folds").to_frame().reset_index()
    for metric in METRICS:
        means = grouped[metric].mean()
        counts = grouped[metric].count()
        standard_deviations = grouped[metric].std(ddof=1)
        standard_deviations = standard_deviations.mask(
            (counts == 1) & means.notna(), 0.0
        )
        metric_summary = pd.DataFrame(
            {
                f"mean_{metric}": means,
                f"{metric}_std": standard_deviations,
            }
        ).reset_index()
        aggregated = aggregated.merge(metric_summary, on=GROUP_COLUMNS, how="left")

    aggregated.insert(0, "experiment", experiment)
    return aggregated[REGISTRY_COLUMNS]


def _load_registry(registry_path: Path, rebuild: bool) -> pd.DataFrame:
    if rebuild or not registry_path.exists():
        return pd.DataFrame(columns=REGISTRY_COLUMNS)

    registry = pd.read_csv(
        registry_path,
        dtype={column: "string" for column in KEY_COLUMNS},
    )
    if registry.empty:
        return pd.DataFrame(columns=REGISTRY_COLUMNS)

    legacy_renames = {
        metric: f"mean_{metric}"
        for metric in METRICS
        if metric in registry.columns and f"mean_{metric}" not in registry.columns
    }
    if legacy_renames:
        registry = registry.rename(columns=legacy_renames)

    missing_keys = [
        column for column in KEY_COLUMNS if column not in registry.columns
    ]
    if missing_keys:
        raise ValueError(
            f"{registry_path} is missing registry keys: {', '.join(missing_keys)}"
        )

    for column in REGISTRY_COLUMNS:
        if column not in registry.columns:
            registry[column] = pd.NA
    return registry


def _write_registry(registry: pd.DataFrame, registry_path: Path) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = registry_path.with_name(f"{registry_path.name}.tmp")
    try:
        registry.to_csv(temporary_path, index=False)
        temporary_path.replace(registry_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _backbone_from_experiment(experiment: object) -> str:
    """Extract a backbone family such as 610_ViT from 610_ViT_logreg."""

    name = str(experiment)
    match = re.match(r"^(?P<backbone>\d+_[A-Za-z0-9]+)(?:_|$)", name)
    return match.group("backbone") if match else name


def _mode_uses_backbone(mode: object) -> bool:
    """Return whether a mode is tied to a specific encoder backbone."""

    normalized = str(mode).strip().casefold()
    return normalized.startswith("frozen") or normalized.startswith("finetun")


def _average_metrics(
    registry: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    values = registry.copy()
    for column in AGGREGATE_METRICS:
        values[column] = pd.to_numeric(values[column], errors="coerce")

    grouped = values.groupby(group_columns, dropna=False, sort=False)
    averaged = grouped[AGGREGATE_METRICS].mean().reset_index()
    averaged = averaged.rename(
        columns=dict(zip(AGGREGATE_METRICS, AVERAGE_COLUMNS))
    )
    metadata = grouped.agg(
        n_feature_rows=("feature", "size"),
        n_datasets=("dataset", "nunique"),
        n_experiments=("experiment", "nunique"),
        modes=("mode", lambda series: "|".join(sorted(set(series.astype(str))))),
        heads=("head", lambda series: "|".join(sorted(set(series.astype(str))))),
    ).reset_index()
    result = metadata.merge(averaged, on=group_columns, how="inner")
    return result.sort_values(
        ["avg_mean_macro_f1", *group_columns],
        ascending=[False, *([True] * len(group_columns))],
        kind="stable",
    ).reset_index(drop=True)


def build_aggregate_summaries(
    registry: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build experiment, backbone, and backbone/probe leaderboards."""

    values = registry.copy()
    values["backbone"] = values["experiment"].map(_backbone_from_experiment)
    values.loc[~values["mode"].map(_mode_uses_backbone), "backbone"] = pd.NA
    experiment_summary = _average_metrics(values, ["experiment"])
    backbone_summary = _average_metrics(values, ["backbone"])
    backbone_probe_summary = _average_metrics(
        values,
        ["backbone", "mode", "head"],
    )
    return experiment_summary, backbone_summary, backbone_probe_summary


def _write_aggregate_summaries(
    registry: pd.DataFrame,
    output_dir: Path,
) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    experiment_summary, backbone_summary, backbone_probe_summary = (
        build_aggregate_summaries(registry)
    )
    outputs = (
        (experiment_summary, output_dir / "experiment_aggregate_summary.csv"),
        (backbone_summary, output_dir / "backbone_aggregate_summary.csv"),
        (
            backbone_probe_summary,
            output_dir / "backbone_head_aggregate_summary.csv",
        ),
    )
    paths: list[Path] = []
    for frame, path in outputs:
        _write_registry(frame, path)
        paths.append(path)
    return tuple(paths)  # type: ignore[return-value]


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    results_dir = args.results_dir.expanduser().resolve()
    if not results_dir.is_dir():
        print(f"Results directory not found: {results_dir}", file=sys.stderr)
        return 2

    registry_path = (
        args.registry.expanduser().resolve()
        if args.registry is not None
        else results_dir / "experiment_registry.csv"
    )
    summaries_dir = (
        args.summaries_dir.expanduser().resolve()
        if args.summaries_dir is not None
        else results_dir
    )
    try:
        existing_registry = _load_registry(registry_path, args.rebuild)
    except (OSError, ValueError) as exc:
        print(f"Cannot load registry: {exc}", file=sys.stderr)
        return 1

    source_paths = _discover_fold_metrics(results_dir)
    summaries: list[pd.DataFrame] = []
    errors: list[str] = []
    for source_path in source_paths:
        experiment = source_path.relative_to(results_dir).parts[0]
        try:
            summaries.append(_aggregate_source(source_path, experiment))
        except (OSError, ValueError) as exc:
            errors.append(str(exc))

    new_rows = (
        pd.concat(summaries, ignore_index=True)
        if summaries
        else pd.DataFrame(columns=REGISTRY_COLUMNS)
    )
    if existing_registry.empty:
        combined = new_rows.copy()
    elif new_rows.empty:
        combined = existing_registry.copy()
    else:
        combined = pd.concat(
            [existing_registry, new_rows],
            ignore_index=True,
        )
    combined = combined.drop_duplicates(subset=KEY_COLUMNS, keep="last")
    combined = combined[REGISTRY_COLUMNS].sort_values(
        KEY_COLUMNS, kind="stable"
    ).reset_index(drop=True)

    try:
        _write_registry(combined, registry_path)
        summary_paths = _write_aggregate_summaries(combined, summaries_dir)
    except OSError as exc:
        print(f"Cannot write registry or summaries: {exc}", file=sys.stderr)
        return 1

    known_experiments = set(existing_registry["experiment"].dropna().astype(str))
    discovered_experiments = set(new_rows["experiment"].dropna().astype(str))
    new_experiment_count = len(discovered_experiments - known_experiments)
    print(
        f"Registry: {registry_path}\n"
        f"Sources processed: {len(source_paths) - len(errors)}\n"
        f"Rows: {len(combined)} | new experiments: {new_experiment_count}"
    )
    print(
        "Aggregate rankings:\n"
        + "\n".join(f"  {path}" for path in summary_paths)
    )
    if not source_paths:
        print("No experiment/*/fold_metrics.csv files were found.")
    for error in errors:
        print(f"Skipped source: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
