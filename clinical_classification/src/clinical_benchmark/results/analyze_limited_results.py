#!/usr/bin/env python3
"""Analyze the five-fold, nine-crop clinical benchmark runs."""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import precision_recall_curve, roc_curve

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from clinical_benchmark.metrics import compute_metrics, logits_to_probabilities


METRICS = ("accuracy", "macro_f1", "auc", "average_precision")
PRIMARY_METRICS = ("macro_f1", "auc")
COMPARISONS = {
    "finetune9_abmil_vs_frozen9_abmil": (
        "finetune9_abmil",
        "frozen9_abmil",
    ),
    "finetune9_abmil_vs_frozen9_logreg": (
        "finetune9_abmil",
        "frozen9_logreg",
    ),
    "frozen9_abmil_vs_frozen9_logreg": (
        "frozen9_abmil",
        "frozen9_logreg",
    ),
}
MODEL_LABELS = {
    "finetune9_abmil": "Fine-tuned 9-crop ABMIL",
    "frozen9_abmil": "Frozen 9-crop ABMIL",
    "frozen9_logreg": "Frozen 9-crop LogReg",
    "frozen10_603_abmil": "Frozen full 603 Conv ABMIL",
    "frozen10_603_logreg": "Frozen full 603 Conv LogReg",
    "frozen10_610_abmil": "Frozen full 610 ViT ABMIL",
    "frozen10_610_logreg": "Frozen full 610 ViT LogReg",
    "frozen10_614_abmil": "Frozen full 614 Swin ABMIL",
    "frozen10_614_logreg": "Frozen full 614 Swin LogReg",
}


def _parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--finetune-root",
        type=Path,
        default=Path(
            "/raid_encrypted/immucan/kacpie/clinical_results/"
            "603_Conv_finetune_src_9crop_5fold_30ep"
        ),
    )
    parser.add_argument(
        "--frozen-root",
        type=Path,
        default=Path(
            "/raid_encrypted/immucan/kacpie/clinical_results/"
            "603_Conv_frozen_src_9crop_5fold_20261127"
        ),
    )
    parser.add_argument(
        "--full-results-root",
        type=Path,
        default=root / "results",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "results" / "analysis_limited_20261128",
    )
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261128)
    return parser.parse_args()


def _observed_mask(values: pd.Series) -> np.ndarray:
    if values.dtype == bool:
        return values.to_numpy(dtype=bool)
    return (
        values.astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes"})
        .to_numpy()
    )


def _load_oof(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame.loc[_observed_mask(frame["observed"])].copy()
    frame["sample_id"] = frame["sample_id"].astype(str)
    frame["label"] = frame["label"].astype(int)
    if frame["sample_id"].duplicated().any():
        raise ValueError(f"Duplicate sample_id values in {path}")
    logit_columns = sorted(
        (column for column in frame if re.fullmatch(r"logit_\d+", column)),
        key=lambda column: int(column.split("_")[1]),
    )
    expected = [f"logit_{index}" for index in range(len(logit_columns))]
    if logit_columns != expected:
        raise ValueError(f"Unexpected logit columns in {path}: {logit_columns}")
    return frame.sort_values("sample_id").reset_index(drop=True)


def _logit_columns(frame: pd.DataFrame) -> list[str]:
    return sorted(
        (column for column in frame if re.fullmatch(r"logit_\d+", column)),
        key=lambda column: int(column.split("_")[1]),
    )


def _metrics(frame: pd.DataFrame) -> dict[str, float]:
    columns = _logit_columns(frame)
    num_classes = 2 if len(columns) == 1 else len(columns)
    return compute_metrics(
        frame["label"].to_numpy(dtype=int),
        frame[columns].to_numpy(dtype=float),
        num_classes,
    )


def _patient_metrics(frame: pd.DataFrame) -> dict[str, float]:
    columns = _logit_columns(frame)
    num_classes = 2 if len(columns) == 1 else len(columns)
    probabilities = logits_to_probabilities(
        frame[columns].to_numpy(dtype=float),
        num_classes,
    )
    labels = frame["label"].to_numpy(dtype=int)
    if num_classes == 2:
        brier = float(np.mean((probabilities - labels) ** 2))
    else:
        one_hot = np.eye(num_classes)[labels]
        brier = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
    result = _metrics(frame)
    result["brier"] = brier
    return result


def _task_key(path: Path) -> tuple[str, str]:
    dataset, feature = path.name.split("__", 1)
    return dataset, feature


def _add_sources(
    records: dict[tuple[str, str, str], dict[str, object]],
    model_id: str,
    mode_dir: Path,
    include: set[tuple[str, str]] | None = None,
) -> None:
    metrics_path = mode_dir / "fold_metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(metrics_path)
    fold_metrics = pd.read_csv(metrics_path)

    for task_dir in sorted(mode_dir.iterdir()):
        if not task_dir.is_dir() or "__" not in task_dir.name:
            continue
        dataset, feature = _task_key(task_dir)
        if include is not None and (dataset, feature) not in include:
            continue
        oof_path = task_dir / "oof_predictions.csv"
        if not oof_path.exists():
            raise FileNotFoundError(oof_path)
        rows = fold_metrics[
            (fold_metrics["dataset"].astype(str) == dataset)
            & (fold_metrics["feature"].astype(str) == feature)
        ].copy()
        if rows.empty:
            raise ValueError(f"No fold metrics for {dataset}/{feature} in {mode_dir}")
        key = (model_id, dataset, feature)
        if key in records:
            previous = records[key]
            previous["fold_metrics"] = pd.concat(
                [previous["fold_metrics"], rows], ignore_index=True
            )
            previous["sources"].append(str(mode_dir))
        else:
            records[key] = {
                "model": model_id,
                "dataset": dataset,
                "feature": feature,
                "fold_metrics": rows,
                "oof_path": oof_path,
                "sources": [str(mode_dir)],
            }


def _build_records(
    finetune_root: Path,
    frozen_root: Path,
    full_results_root: Path,
) -> dict[tuple[str, str, str], dict[str, object]]:
    records: dict[tuple[str, str, str], dict[str, object]] = {}
    _add_sources(
        records,
        "finetune9_abmil",
        finetune_root / "danenberg" / "finetune",
        {
            ("danenberg", "Grade"),
            ("danenberg", "ERStatus"),
            ("danenberg", "ERBB2_pos"),
            ("danenberg", "PAM50"),
        },
    )
    _add_sources(
        records,
        "finetune9_abmil",
        finetune_root / "cords" / "finetune",
        {("cords", "Grade"), ("cords", "Relapse")},
    )
    _add_sources(
        records,
        "finetune9_abmil",
        finetune_root / "cords_DX_only_11451_fallback" / "finetune",
        {("cords", "DX.name")},
    )
    for head, model_id in (
        ("logreg", "frozen9_logreg"),
        ("gated_abmil", "frozen9_abmil"),
    ):
        _add_sources(records, model_id, frozen_root / head / "frozen")

    full_experiments = (
        ("603_Conv_abmil", "frozen10_603_abmil"),
        ("603_Conv_logreg", "frozen10_603_logreg"),
        ("610_ViT_abmil", "frozen10_610_abmil"),
        ("610_ViT_logreg", "frozen10_610_logreg"),
        ("614_Swin_abmil", "frozen10_614_abmil"),
        ("614_Swin_logreg", "frozen10_614_logreg"),
    )
    for directory, model_id in full_experiments:
        _add_sources(
            records,
            model_id,
            full_results_root / directory / "frozen",
        )
    return records


def _summary_tables(
    records: dict[tuple[str, str, str], dict[str, object]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    manifest_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    patient_rows: list[dict[str, object]] = []
    for key, record in sorted(records.items()):
        model_id, dataset, feature = key
        fold_metrics = record["fold_metrics"]
        oof = _load_oof(Path(record["oof_path"]))
        oof_metrics = _patient_metrics(oof)
        manifest_rows.append(
            {
                "model": model_id,
                "dataset": dataset,
                "feature": feature,
                "n_folds": int(len(fold_metrics)),
                "n_patients": int(len(oof)),
                "sources": "|".join(record["sources"]),
                "oof_path": str(record["oof_path"]),
            }
        )
        for metric in METRICS:
            values = pd.to_numeric(fold_metrics[metric], errors="coerce")
            summary_rows.append(
                {
                    "model": model_id,
                    "dataset": dataset,
                    "feature": feature,
                    "metric": metric,
                    "n_folds": int(values.notna().sum()),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),
                    "median": float(values.median()),
                    "min": float(values.min()),
                    "max": float(values.max()),
                    "oof_value": float(oof_metrics[metric]),
                }
            )
        patient_rows.append(
            {
                "model": model_id,
                "dataset": dataset,
                "feature": feature,
                "n_patients": int(len(oof)),
                **oof_metrics,
            }
        )
    return (
        pd.DataFrame(manifest_rows),
        pd.DataFrame(summary_rows),
        pd.DataFrame(patient_rows),
    )


def _paired_fold_table(
    records: dict[tuple[str, str, str], dict[str, object]],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for comparison, (left_model, right_model) in COMPARISONS.items():
        keys = sorted(
            {
                (dataset, feature)
                for model, dataset, feature in records
                if model in {left_model, right_model}
            }
        )
        for dataset, feature in keys:
            left = records.get((left_model, dataset, feature))
            right = records.get((right_model, dataset, feature))
            if left is None or right is None:
                continue
            left_metrics = left["fold_metrics"]
            right_metrics = right["fold_metrics"]
            paired = left_metrics[["fold", *METRICS]].merge(
                right_metrics[["fold", *METRICS]],
                on="fold",
                suffixes=("_left", "_right"),
                validate="one_to_one",
            )
            for metric in METRICS:
                delta = (
                    paired[f"{metric}_left"] - paired[f"{metric}_right"]
                ).dropna()
                if delta.empty:
                    continue
                mean_delta = float(delta.mean())
                standard_deviation = float(delta.std(ddof=1))
                standard_error = standard_deviation / math.sqrt(len(delta))
                if len(delta) > 1:
                    low, high = stats.t.interval(
                        0.95,
                        len(delta) - 1,
                        loc=mean_delta,
                        scale=standard_error,
                    )
                else:
                    low = high = mean_delta
                rows.append(
                    {
                        "comparison": comparison,
                        "left_model": left_model,
                        "right_model": right_model,
                        "dataset": dataset,
                        "feature": feature,
                        "metric": metric,
                        "n_folds": int(len(delta)),
                        "mean_delta": mean_delta,
                        "std_delta": standard_deviation,
                        "se_delta": standard_error,
                        "ci95_low": float(low),
                        "ci95_high": float(high),
                        "wins": int((delta > 0).sum()),
                        "ties": int((delta == 0).sum()),
                    }
                )
    return pd.DataFrame(rows)


def _align_pairs(
    left: pd.DataFrame,
    right: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    left_columns = _logit_columns(left)
    right_columns = _logit_columns(right)
    merged = left[["sample_id", "label", *left_columns]].merge(
        right[["sample_id", "label", *right_columns]],
        on="sample_id",
        suffixes=("_left", "_right"),
        validate="one_to_one",
    )
    if merged.empty:
        raise ValueError("No overlapping patients in paired comparison")
    if not np.array_equal(
        merged["label_left"].to_numpy(),
        merged["label_right"].to_numpy(),
    ):
        raise ValueError("Paired models disagree on patient labels")
    if len(left_columns) != len(right_columns):
        raise ValueError("Paired models have different class counts")
    return (
        merged["label_left"].to_numpy(dtype=int),
        merged[[f"{column}_left" for column in left_columns]].to_numpy(
            dtype=float
        ),
        merged[[f"{column}_right" for column in right_columns]].to_numpy(
            dtype=float
        ),
    )


def _stratified_indices(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    sampled: list[np.ndarray] = []
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        sampled.append(rng.choice(indices, size=len(indices), replace=True))
    return np.concatenate(sampled)


def _holm_adjust(values: Iterable[float]) -> list[float]:
    raw = np.asarray(list(values), dtype=float)
    order = np.argsort(raw)
    adjusted = np.empty_like(raw)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(raw) - rank) * raw[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def _patient_comparisons(
    records: dict[tuple[str, str, str], dict[str, object]],
    bootstrap: int,
    permutations: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for comparison, (left_model, right_model) in COMPARISONS.items():
        keys = sorted(
            {
                (dataset, feature)
                for model, dataset, feature in records
                if model in {left_model, right_model}
            }
        )
        for dataset, feature in keys:
            left_record = records.get((left_model, dataset, feature))
            right_record = records.get((right_model, dataset, feature))
            if left_record is None or right_record is None:
                continue
            labels, left_logits, right_logits = _align_pairs(
                _load_oof(Path(left_record["oof_path"])),
                _load_oof(Path(right_record["oof_path"])),
            )
            num_classes = 2 if left_logits.shape[1] == 1 else left_logits.shape[1]
            left_metrics = compute_metrics(labels, left_logits, num_classes)
            right_metrics = compute_metrics(labels, right_logits, num_classes)
            bootstrap_values = {
                metric: [] for metric in PRIMARY_METRICS
            }
            permutation_values = {
                metric: [] for metric in PRIMARY_METRICS
            }
            for _ in range(bootstrap):
                indices = _stratified_indices(labels, rng)
                boot_labels = labels[indices]
                left_boot = compute_metrics(
                    boot_labels,
                    left_logits[indices],
                    num_classes,
                )
                right_boot = compute_metrics(
                    boot_labels,
                    right_logits[indices],
                    num_classes,
                )
                for metric in PRIMARY_METRICS:
                    bootstrap_values[metric].append(
                        left_boot[metric] - right_boot[metric]
                    )
            for _ in range(permutations):
                swap = rng.random(len(labels)) < 0.5
                left_permuted = np.where(
                    swap[:, None], right_logits, left_logits
                )
                right_permuted = np.where(
                    swap[:, None], left_logits, right_logits
                )
                left_permuted_metrics = compute_metrics(
                    labels,
                    left_permuted,
                    num_classes,
                )
                right_permuted_metrics = compute_metrics(
                    labels,
                    right_permuted,
                    num_classes,
                )
                for metric in PRIMARY_METRICS:
                    permutation_values[metric].append(
                        left_permuted_metrics[metric]
                        - right_permuted_metrics[metric]
                    )
            for metric in PRIMARY_METRICS:
                observed = left_metrics[metric] - right_metrics[metric]
                boot = np.asarray(bootstrap_values[metric], dtype=float)
                permutation = np.asarray(
                    permutation_values[metric], dtype=float
                )
                finite_permutation = permutation[np.isfinite(permutation)]
                p_value = (
                    (np.sum(np.abs(finite_permutation) >= abs(observed)) + 1)
                    / (len(finite_permutation) + 1)
                )
                rows.append(
                    {
                        "comparison": comparison,
                        "left_model": left_model,
                        "right_model": right_model,
                        "dataset": dataset,
                        "feature": feature,
                        "metric": metric,
                        "n_patients": int(len(labels)),
                        "left_value": float(left_metrics[metric]),
                        "right_value": float(right_metrics[metric]),
                        "delta": float(observed),
                        "bootstrap_ci95_low": float(
                            np.nanpercentile(boot, 2.5)
                        ),
                        "bootstrap_ci95_high": float(
                            np.nanpercentile(boot, 97.5)
                        ),
                        "permutation_p": float(p_value),
                        "n_bootstrap": int(bootstrap),
                        "n_permutations": int(permutations),
                    }
                )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["holm_p"] = np.nan
    for _, group in frame.groupby(["comparison", "metric"], sort=False):
        frame.loc[group.index, "holm_p"] = _holm_adjust(
            group["permutation_p"]
        )
    return frame.sort_values(
        ["comparison", "metric", "dataset", "feature"]
    ).reset_index(drop=True)


def _random_effects(values: np.ndarray, variances: np.ndarray) -> dict[str, float]:
    valid = np.isfinite(values) & np.isfinite(variances) & (variances > 0)
    values = values[valid]
    variances = variances[valid]
    if len(values) == 0:
        return {
            "n_endpoints": 0,
            "pooled_delta": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "p_value": float("nan"),
            "tau2": float("nan"),
            "i2": float("nan"),
        }
    fixed_weights = 1.0 / variances
    fixed_mean = float(np.sum(fixed_weights * values) / fixed_weights.sum())
    q_value = float(np.sum(fixed_weights * (values - fixed_mean) ** 2))
    degrees = len(values) - 1
    c_value = float(
        fixed_weights.sum()
        - np.sum(fixed_weights**2) / fixed_weights.sum()
    )
    tau2 = (
        max(0.0, (q_value - degrees) / c_value)
        if degrees > 0 and c_value > 0
        else 0.0
    )
    random_weights = 1.0 / (variances + tau2)
    pooled = float(np.sum(random_weights * values) / random_weights.sum())
    standard_error = float(math.sqrt(1.0 / random_weights.sum()))
    low, high = stats.norm.interval(
        0.95, loc=pooled, scale=standard_error
    )
    z_value = pooled / standard_error if standard_error > 0 else 0.0
    p_value = float(2.0 * stats.norm.sf(abs(z_value)))
    i2 = (
        max(0.0, (q_value - degrees) / q_value) * 100.0
        if q_value > 0
        else 0.0
    )
    return {
        "n_endpoints": int(len(values)),
        "pooled_delta": pooled,
        "ci95_low": float(low),
        "ci95_high": float(high),
        "p_value": p_value,
        "tau2": tau2,
        "i2": i2,
    }


def _overall_effects(paired_folds: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (comparison, metric), group in paired_folds.groupby(
        ["comparison", "metric"], sort=False
    ):
        for dataset in ("all", "danenberg", "cords"):
            selected = group if dataset == "all" else group[group["dataset"] == dataset]
            if selected.empty:
                continue
            effects = _random_effects(
                selected["mean_delta"].to_numpy(dtype=float),
                selected["se_delta"].to_numpy(dtype=float) ** 2,
            )
            rows.append(
                {
                    "comparison": comparison,
                    "metric": metric,
                    "dataset": dataset,
                    **effects,
                    "macro_average_delta": float(
                        selected["mean_delta"].mean()
                    ),
                }
            )
    return pd.DataFrame(rows)


def _endpoint_label(dataset: object, feature: object) -> str:
    return f"{dataset} / {feature}"


def _forest_plot(
    patient: pd.DataFrame,
    overall: pd.DataFrame,
    comparison: str,
    metric: str,
    output: Path,
) -> None:
    values = patient[
        (patient["comparison"] == comparison)
        & (patient["metric"] == metric)
    ].copy()
    if values.empty:
        return
    values = values.sort_values(["dataset", "feature"])
    labels = [
        _endpoint_label(dataset, feature)
        for dataset, feature in values[["dataset", "feature"]].itertuples(
            index=False
        )
    ]
    deltas = values["delta"].to_numpy(dtype=float)
    lower = deltas - values["bootstrap_ci95_low"].to_numpy(dtype=float)
    upper = values["bootstrap_ci95_high"].to_numpy(dtype=float) - deltas
    y_positions = np.arange(len(values))

    overall_row = overall[
        (overall["comparison"] == comparison)
        & (overall["metric"] == metric)
        & (overall["dataset"] == "all")
    ]
    figure, axis = plt.subplots(figsize=(8, 4.8))
    colours = [
        "#2a6fbb" if dataset == "danenberg" else "#c44e52"
        for dataset in values["dataset"]
    ]
    axis.errorbar(
        deltas,
        y_positions,
        xerr=np.vstack([lower, upper]),
        fmt="o",
        ecolor="#555555",
        capsize=3,
        markersize=6,
        linestyle="none",
        zorder=3,
    )
    for y_position, colour in zip(y_positions, colours):
        axis.plot(
            deltas[y_position],
            y_position,
            marker="o",
            color=colour,
            markersize=7,
            zorder=4,
        )
    axis.axvline(0.0, color="black", linewidth=1)
    axis.set_yticks(y_positions)
    axis.set_yticklabels(labels)
    axis.invert_yaxis()
    ylabel = "Macro-F1 difference" if metric == "macro_f1" else "AUROC difference"
    axis.set_xlabel(f"{MODEL_LABELS[COMPARISONS[comparison][0]]} − "
                    f"{MODEL_LABELS[COMPARISONS[comparison][1]]}")
    axis.set_title(f"Paired endpoint effect: {ylabel}", loc="left", weight="bold")
    axis.grid(axis="x", alpha=0.25)
    if not overall_row.empty:
        item = overall_row.iloc[0]
        pooled = float(item["pooled_delta"])
        low = float(item["ci95_low"])
        high = float(item["ci95_high"])
        axis.errorbar(
            pooled,
            len(values) + 0.6,
            xerr=np.array([[pooled - low], [high - pooled]]),
            fmt="D",
            color="black",
            capsize=4,
            markersize=8,
        )
        axis.set_yticks([*y_positions, len(values) + 0.6])
        axis.set_yticklabels([*labels, "Random-effects overall"])
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def _fold_pair_plot(
    records: dict[tuple[str, str, str], dict[str, object]],
    output: Path,
) -> None:
    rows: list[pd.DataFrame] = []
    for (model, dataset, feature), record in records.items():
        if model not in {"finetune9_abmil", "frozen9_abmil"}:
            continue
        frame = record["fold_metrics"][["fold", "macro_f1"]].copy()
        frame["model"] = model
        frame["dataset"] = dataset
        frame["feature"] = feature
        rows.append(frame)
    if not rows:
        return
    combined = pd.concat(rows, ignore_index=True)
    wide = combined.pivot_table(
        index=["dataset", "feature", "fold"],
        columns="model",
        values="macro_f1",
    ).reset_index()
    figure, axis = plt.subplots(figsize=(6.5, 5.4))
    markers = {"Grade": "o", "Relapse": "s", "DX.name": "^",
               "ERStatus": "P", "ERBB2_pos": "X", "PAM50": "D"}
    for (dataset, feature), group in wide.groupby(["dataset", "feature"]):
        axis.scatter(
            group["frozen9_abmil"],
            group["finetune9_abmil"],
            label=_endpoint_label(dataset, feature),
            marker=markers.get(str(feature), "o"),
            s=32,
            alpha=0.8,
        )
    low = float(np.nanmin(wide[["frozen9_abmil", "finetune9_abmil"]].to_numpy()))
    high = float(np.nanmax(wide[["frozen9_abmil", "finetune9_abmil"]].to_numpy()))
    axis.plot([low, high], [low, high], linestyle="--", color="black", linewidth=1)
    axis.set_xlabel("Frozen 9-crop ABMIL macro-F1")
    axis.set_ylabel("Fine-tuned 9-crop ABMIL macro-F1")
    axis.set_title("Paired fold-level macro-F1", loc="left", weight="bold")
    axis.legend(fontsize=7, ncol=2, frameon=False)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def _heatmap_plot(summary: pd.DataFrame, output: Path) -> None:
    selected_models = [
        "frozen9_logreg",
        "frozen9_abmil",
        "finetune9_abmil",
        "frozen10_603_logreg",
        "frozen10_603_abmil",
    ]
    values = summary[
        (summary["metric"] == "macro_f1")
        & (summary["model"].isin(selected_models))
    ].copy()
    values["endpoint"] = [
        _endpoint_label(dataset, feature)
        for dataset, feature in values[["dataset", "feature"]].itertuples(
            index=False
        )
    ]
    matrix = values.pivot_table(
        index="endpoint",
        columns="model",
        values="mean",
    ).reindex(columns=selected_models)
    matrix = matrix.sort_index()
    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    image = axis.imshow(matrix.to_numpy(dtype=float), aspect="auto", cmap="viridis")
    axis.set_xticks(np.arange(len(matrix.columns)))
    axis.set_xticklabels(
        [MODEL_LABELS.get(model, model) for model in matrix.columns],
        rotation=25,
        ha="right",
        fontsize=8,
    )
    axis.set_yticks(np.arange(len(matrix.index)))
    axis.set_yticklabels(matrix.index, fontsize=8)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix.iloc[row, column]
            if pd.notna(value):
                axis.text(
                    column,
                    row,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    color="white" if value < 0.6 else "black",
                    fontsize=7,
                )
    axis.set_title("Macro-F1: reduced-input and full-input context", loc="left", weight="bold")
    figure.colorbar(image, ax=axis, label="Mean macro-F1")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def _roc_pr_plot(
    records: dict[tuple[str, str, str], dict[str, object]],
    output: Path,
) -> None:
    endpoints = sorted(
        {
            (dataset, feature)
            for model, dataset, feature in records
            if model in {"finetune9_abmil", "frozen9_abmil"}
        }
    )
    if not endpoints:
        return
    figure, axes = plt.subplots(len(endpoints), 2, figsize=(9, 2.5 * len(endpoints)))
    if len(endpoints) == 1:
        axes = np.asarray([axes])
    colours = {"finetune9_abmil": "#c44e52", "frozen9_abmil": "#2a6fbb"}
    for row, (dataset, feature) in enumerate(endpoints):
        for model in ("frozen9_abmil", "finetune9_abmil"):
            record = records.get((model, dataset, feature))
            if record is None:
                continue
            frame = _load_oof(Path(record["oof_path"]))
            columns = _logit_columns(frame)
            num_classes = 2 if len(columns) == 1 else len(columns)
            probabilities = logits_to_probabilities(
                frame[columns].to_numpy(dtype=float), num_classes
            )
            labels = frame["label"].to_numpy(dtype=int)
            if num_classes == 2:
                y_true = labels
                scores = probabilities
            else:
                y_true = np.eye(num_classes)[labels].ravel()
                scores = probabilities.ravel()
            false_positive, true_positive, _ = roc_curve(y_true, scores)
            precision, recall, _ = precision_recall_curve(y_true, scores)
            axes[row, 0].plot(
                false_positive,
                true_positive,
                color=colours[model],
                label=MODEL_LABELS[model],
                linewidth=1.2,
            )
            axes[row, 1].plot(
                recall,
                precision,
                color=colours[model],
                label=MODEL_LABELS[model],
                linewidth=1.2,
            )
        axes[row, 0].plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=0.8)
        axes[row, 0].set_title(f"ROC: {_endpoint_label(dataset, feature)}", fontsize=9)
        axes[row, 0].set_xlabel("False positive rate", fontsize=7)
        axes[row, 0].set_ylabel("True positive rate", fontsize=7)
        axes[row, 1].set_title(f"PR: {_endpoint_label(dataset, feature)}", fontsize=9)
        axes[row, 1].set_xlabel("Recall", fontsize=7)
        axes[row, 1].set_ylabel("Precision", fontsize=7)
        axes[row, 0].grid(alpha=0.2)
        axes[row, 1].grid(alpha=0.2)
    axes[0, 0].legend(fontsize=7, frameon=False)
    axes[0, 1].legend(fontsize=7, frameon=False)
    figure.suptitle(
        "Out-of-fold discrimination: fine-tuned versus frozen 9-crop ABMIL",
        weight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.98))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=180, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def _write_report(
    output: Path,
    manifest: pd.DataFrame,
    patient: pd.DataFrame,
    overall: pd.DataFrame,
) -> None:
    primary_comparison = "finetune9_abmil_vs_frozen9_abmil"
    lines = [
        "# Limited-input clinical benchmark analysis",
        "",
        "The primary analysis compares fine-tuned ABMIL and frozen ABMIL on "
        "the same patient-level five-fold splits and central nine-crop inputs.",
        "",
        "## Analysis coverage",
        "",
        f"- Included model/endpoint records: {len(manifest)}",
        f"- Included five-fold endpoints: "
        f"{int((manifest['n_folds'] == 5).sum())}",
        "- The old full-input frozen experiments use ten folds and are shown "
        "only as descriptive context, not as a crop-ablation test.",
        "",
        "## Patient-level primary comparisons",
        "",
        "| Endpoint | Macro-F1 Δ (95% CI) | raw p | Holm p | AUROC Δ (95% CI) | raw p | Holm p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in sorted(
        set(patient.loc[patient["comparison"] == primary_comparison, "dataset"])
    ):
        subset = patient[
            (patient["comparison"] == primary_comparison)
            & (patient["dataset"] == dataset)
        ]
        feature_rows = sorted(subset["feature"].unique())
        for feature in feature_rows:
            task = subset[subset["feature"] == feature].set_index("metric")
            if "macro_f1" not in task.index or "auc" not in task.index:
                continue
            f1 = task.loc["macro_f1"]
            auc = task.loc["auc"]
            lines.append(
                f"| {_endpoint_label(dataset, feature)} | "
                f"{f1['delta']:.3f} "
                f"[{f1['bootstrap_ci95_low']:.3f}, "
                f"{f1['bootstrap_ci95_high']:.3f}] | "
                f"{f1['permutation_p']:.3f} | {f1['holm_p']:.3f} | "
                f"{auc['delta']:.3f} "
                f"[{auc['bootstrap_ci95_low']:.3f}, "
                f"{auc['bootstrap_ci95_high']:.3f}] | "
                f"{auc['permutation_p']:.3f} | {auc['holm_p']:.3f} |"
            )
    lines.extend(["", "## Overall effects", ""])
    overall_primary = overall[
        overall["comparison"].isin(COMPARISONS)
        & (overall["dataset"] == "all")
    ]
    if not overall_primary.empty:
        lines.extend(
            [
                "| Comparison | Metric | Pooled Δ | 95% CI | p | I² |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for row in overall_primary.itertuples(index=False):
            lines.append(
                f"| {row.comparison} | {row.metric} | "
                f"{row.pooled_delta:.3f} | "
                f"[{row.ci95_low:.3f}, {row.ci95_high:.3f}] | "
                f"{row.p_value:.4f} | {row.i2:.1f}% |"
            )
    lines.extend(
        [
            "",
            "## Interpretation guardrails",
            "",
            "- Patient bootstrap intervals quantify uncertainty over patients, "
            "not variability between training folds.",
            "- Permutation p-values and Holm correction are reported within "
            "each model comparison and metric.",
            "- OOF predictions are joined by patient ID, and labels are checked "
            "for equality before any paired calculation.",
            "- The nine-crop frozen and fine-tuned models are directly comparable. "
            "A valid crop ablation still requires rerunning full-input frozen "
            "models on the same five folds.",
        ]
    )
    (output / "analysis_report.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = _build_records(
        args.finetune_root,
        args.frozen_root,
        args.full_results_root,
    )
    manifest, summary, patient_metrics = _summary_tables(records)
    grouped_summary = summary.groupby(["model", "metric"])
    model_overall = (
        grouped_summary["mean"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(
            columns={
                "mean": "mean_across_endpoints",
                "std": "std_across_endpoints",
            }
        )
        .merge(
            grouped_summary.size().rename("n_endpoints").reset_index(),
            on=["model", "metric"],
        )
    )
    paired_folds = _paired_fold_table(records)
    patient_comparisons = _patient_comparisons(
        records,
        args.bootstrap,
        args.permutations,
        args.seed,
    )
    overall = _overall_effects(paired_folds)

    manifest.to_csv(args.output_dir / "manifest.csv", index=False)
    summary.to_csv(args.output_dir / "endpoint_fold_summary.csv", index=False)
    model_overall.to_csv(
        args.output_dir / "model_overall_summary.csv", index=False
    )
    patient_metrics.to_csv(
        args.output_dir / "patient_oof_metrics.csv", index=False
    )
    paired_folds.to_csv(
        args.output_dir / "paired_fold_differences.csv", index=False
    )
    patient_comparisons.to_csv(
        args.output_dir / "paired_patient_tests.csv", index=False
    )
    overall.to_csv(args.output_dir / "overall_meta_analysis.csv", index=False)

    figures = args.output_dir / "figures"
    primary = "finetune9_abmil_vs_frozen9_abmil"
    secondary = "finetune9_abmil_vs_frozen9_logreg"
    _forest_plot(
        patient_comparisons,
        overall,
        primary,
        "macro_f1",
        figures / "forest_primary_macro_f1",
    )
    _forest_plot(
        patient_comparisons,
        overall,
        primary,
        "auc",
        figures / "forest_primary_auc",
    )
    _forest_plot(
        patient_comparisons,
        overall,
        secondary,
        "macro_f1",
        figures / "forest_secondary_logreg_macro_f1",
    )
    _fold_pair_plot(records, figures / "paired_fold_macro_f1")
    _heatmap_plot(summary, figures / "model_endpoint_macro_f1_heatmap")
    _roc_pr_plot(records, figures / "primary_roc_pr")
    _write_report(
        args.output_dir,
        manifest,
        patient_comparisons,
        overall,
    )
    print(f"Analysis written to {args.output_dir}")
    print(manifest.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
