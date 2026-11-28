#!/usr/bin/env python3
"""Plot handcrafted, frozen-embedding, and joined input triplets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


@dataclass(frozen=True)
class InputSpec:
    input_id: str
    label: str
    representation: str
    pooling: str
    color: str


INPUT_SPECS = (
    InputSpec(
        "handcrafted",
        "Handcrafted IMC",
        "handcrafted_crop",
        "source",
        "#8ecae6",
    ),
    InputSpec(
        "embeddings",
        "Foundation embeddings",
        "frozen_embeddings",
        "mean",
        "#f4a261",
    ),
    InputSpec(
        "joined",
        "Joined",
        "frozen_embeddings_handcrafted",
        "mean",
        "#90be6d",
    ),
)
INPUT_BY_ID = {spec.input_id: spec for spec in INPUT_SPECS}
METRICS = (
    ("accuracy", "Accuracy"),
    ("macro_f1", "Macro-F1"),
    ("auc", "ROC AUC"),
    ("average_precision", "Average precision"),
)
REQUIRED_COLUMNS = {
    "dataset",
    "feature",
    "representation",
    "pooling",
    "model",
    "fold",
    *(metric for metric, _label in METRICS),
}
TASK_DISPLAY_LABELS = {
    ("cords", "DX.name"): ("Cords", "Diagnosis"),
    ("cords", "Grade"): ("Cords", "Grade"),
    ("cords", "Relapse"): ("Cords", "Relapse"),
    ("danenberg", "ERBB2_pos"): ("Danenberg", "ERBB2"),
    ("danenberg", "ERStatus"): ("Danenberg", "ER status"),
    ("danenberg", "Grade"): ("Danenberg", "Grade"),
    ("danenberg", "PAM50"): ("Danenberg", "PAM50"),
}
MODEL_DISPLAY_LABELS = {
    "class_prior": "training-fold class prior",
    "logistic_l2": "L2 logistic regression",
}


def _resolve_table(path: Path) -> Path:
    path = path.expanduser().resolve()
    if path.is_dir():
        path = path / "fold_metrics.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def load_input_triplets(
    path: Path,
    *,
    model: str = "logistic_l2",
) -> pd.DataFrame:
    """Load complete paired fold results for the three input sources."""

    table_path = _resolve_table(path)
    frame = pd.read_csv(table_path)
    missing_columns = REQUIRED_COLUMNS - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"{table_path} is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    frame = frame[frame["model"].astype(str).eq(model)].copy()
    if frame.empty:
        raise ValueError(f"No {model!r} rows were found in {table_path}.")
    for metric, _label in METRICS:
        frame[metric] = pd.to_numeric(frame[metric], errors="coerce")

    task_keys = frame[["dataset", "feature"]].drop_duplicates()
    input_frames: list[pd.DataFrame] = []
    missing_inputs: list[str] = []
    for spec in INPUT_SPECS:
        selected = frame[
            frame["representation"].astype(str).eq(spec.representation)
            & frame["pooling"].astype(str).eq(spec.pooling)
        ].copy()
        present = set(
            selected[["dataset", "feature"]].itertuples(index=False, name=None)
        )
        absent = [
            f"{dataset}/{feature}"
            for dataset, feature in task_keys.itertuples(index=False, name=None)
            if (dataset, feature) not in present
        ]
        if absent:
            missing_inputs.append(f"{spec.label}: {', '.join(absent)}")
        selected["input"] = spec.input_id
        selected["input_label"] = spec.label
        input_frames.append(selected)

    if missing_inputs:
        raise ValueError(
            f"Incomplete input triplets in {table_path}:\n"
            + "\n".join(missing_inputs)
        )

    combined = pd.concat(input_frames, ignore_index=True)
    duplicates = combined.duplicated(
        ["dataset", "feature", "input", "fold"],
        keep=False,
    )
    if duplicates.any():
        examples = combined.loc[
            duplicates,
            ["dataset", "feature", "input", "fold"],
        ].head(10)
        raise ValueError(
            "Duplicate fold rows prevent paired reporting:\n"
            + examples.to_string(index=False)
        )

    fold_counts = combined.groupby(
        ["dataset", "feature", "input"],
        observed=True,
    )["fold"].nunique()
    inconsistent = fold_counts.groupby(level=[0, 1]).nunique()
    if (inconsistent > 1).any():
        raise ValueError(
            "Different inputs have different fold counts for at least one task."
        )
    return combined


def summarize_input_triplets(fold_frame: pd.DataFrame) -> pd.DataFrame:
    """Return mean and sample standard deviation per input and task."""

    keys = ["dataset", "feature", "input", "input_label"]
    grouped = fold_frame.groupby(keys, observed=True, sort=False)
    summary = grouped.size().rename("n_folds").reset_index()
    for metric, _label in METRICS:
        summary[f"mean_{metric}"] = grouped[metric].mean().to_numpy()
        summary[f"{metric}_std"] = grouped[metric].std(ddof=1).to_numpy()

    task_order = {
        task: index
        for index, task in enumerate(
            sorted(
                summary[["dataset", "feature"]]
                .drop_duplicates()
                .itertuples(index=False, name=None),
                key=lambda item: (str(item[0]).casefold(), str(item[1]).casefold()),
            )
        )
    }
    input_order = {
        spec.input_id: index for index, spec in enumerate(INPUT_SPECS)
    }
    summary["_task_order"] = [
        task_order[(dataset, feature)]
        for dataset, feature in zip(summary["dataset"], summary["feature"])
    ]
    summary["_input_order"] = summary["input"].map(input_order)
    summary = summary.sort_values(
        ["_task_order", "_input_order"],
        kind="stable",
    ).drop(columns=["_task_order", "_input_order"])
    return summary.reset_index(drop=True)


def task_display_label(dataset: object, feature: object) -> str:
    """Return a concise publication label for a dataset-feature task."""

    dataset_key = str(dataset)
    feature_key = str(feature)
    mapped = TASK_DISPLAY_LABELS.get(
        (dataset_key.casefold(), feature_key)
    )
    if mapped is None:
        mapped = (
            dataset_key.replace("_", " ").replace("-", " ").title(),
            feature_key.replace("_", " ").replace(".", " ").title(),
        )
    return f"{mapped[0]}\n{mapped[1]}"


def plot_input_triplets(
    fold_frame: pd.DataFrame,
    output_path: Path,
    *,
    title: str = "Foundation fixed-vector input comparison",
    model: str = "logistic_l2",
    dpi: int = 300,
    show: bool = False,
) -> tuple[Path, Path]:
    """Render grouped triplets with standard deviation from paired folds."""

    summary = summarize_input_triplets(fold_frame)
    tasks = (
        summary[["dataset", "feature"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    tasks = list(tasks)
    if not tasks:
        raise ValueError("No complete tasks are available to plot.")

    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        2,
        2,
        figsize=(15.5, 9.5),
        constrained_layout=True,
    )
    positions = np.arange(len(tasks), dtype=float)
    width = 0.24
    offsets = np.linspace(
        -width,
        width,
        num=len(INPUT_SPECS),
        dtype=float,
    )
    lookup = summary.set_index(["dataset", "feature", "input"])

    for axis, (metric, metric_label) in zip(axes.flat, METRICS):
        for offset, spec in zip(offsets, INPUT_SPECS):
            means: list[float] = []
            standard_deviations: list[float] = []
            for dataset, feature in tasks:
                row = lookup.loc[(dataset, feature, spec.input_id)]
                means.append(float(row[f"mean_{metric}"]))
                standard_deviation = row[f"{metric}_std"]
                standard_deviations.append(
                    0.0 if pd.isna(standard_deviation) else float(standard_deviation)
                )
            axis.bar(
                positions + offset,
                means,
                width=width * 0.92,
                color=spec.color,
                edgecolor="#263238",
                linewidth=0.55,
                yerr=standard_deviations,
                error_kw={
                    "ecolor": "#37474f",
                    "elinewidth": 0.9,
                    "capsize": 2.5,
                    "capthick": 0.8,
                },
                label=spec.label,
                zorder=3,
            )

        axis.set_title(metric_label, fontsize=11.5, fontweight="semibold")
        axis.set_ylim(0.0, 1.05)
        axis.set_xticks(positions)
        axis.set_xticklabels(
            [
                task_display_label(dataset, feature)
                for dataset, feature in tasks
            ],
            rotation=35,
            ha="right",
            fontsize=8.5,
        )
        axis.set_ylabel(metric_label)
        axis.grid(axis="y", color="#b0bec5", alpha=0.45, linewidth=0.6)
        axis.set_axisbelow(True)
        axis.margins(x=0.025)

    handles = [
        Patch(facecolor=spec.color, edgecolor="#263238", label=spec.label)
        for spec in INPUT_SPECS
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        ncol=len(INPUT_SPECS),
        frameon=False,
        bbox_to_anchor=(0.5, 1.035),
    )
    figure.suptitle(
        f"{title}\nBars: fold mean; error bars: fold standard deviation "
        f"({MODEL_DISPLAY_LABELS.get(model, model)})",
        fontsize=13,
        y=1.075,
    )
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")

    data_path = output_path.with_name(f"{output_path.stem}_data.csv")
    summary.to_csv(data_path, index=False)
    if show:
        plt.show()
    plt.close(figure)
    return output_path, data_path


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description=(
            "Plot handcrafted, frozen foundation-model mean-embedding and joined "
            "input triplets from paired classical fold metrics."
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
        help=(
            "fold_metrics.csv or a result directory containing it. "
            "Defaults to the focused foundation-model input-triplet results."
        ),
    )
    parser.add_argument("--model", default="logistic_l2")
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            root
            / "clinical_benchmark/analysis/figures/"
            "input_triplets_logistic_l2.png"
        ),
    )
    parser.add_argument(
        "--title",
        default="Foundation fixed-vector input comparison",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = _parse_args(argv)
    fold_frame = load_input_triplets(args.fold_metrics, model=args.model)
    plot_path, data_path = plot_input_triplets(
        fold_frame,
        args.output,
        title=args.title,
        model=args.model,
        dpi=args.dpi,
        show=args.show,
    )
    print(f"Plot: {plot_path}")
    print(f"Plot data: {data_path}")


if __name__ == "__main__":
    main()
