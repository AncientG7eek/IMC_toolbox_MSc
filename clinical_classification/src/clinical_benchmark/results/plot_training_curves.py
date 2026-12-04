#!/usr/bin/env python3
"""Plot existing fine-tuning epoch histories without retraining."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


ENDPOINT_LABELS = {
    ("cords", "DX.name"): "Cords: Diagnosis",
    ("cords", "Grade"): "Cords: Grade",
    ("cords", "Relapse"): "Cords: Relapse",
    ("danenberg", "ERBB2_pos"): "Danenberg: ERBB2",
    ("danenberg", "ERStatus"): "Danenberg: ER status",
    ("danenberg", "Grade"): "Danenberg: Grade",
    ("danenberg", "PAM50"): "Danenberg: PAM50",
}
ENDPOINT_ORDER = {
    key: index for index, key in enumerate(ENDPOINT_LABELS)
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 15,
        "axes.titlesize": 16.5,
        "axes.labelsize": 15,
        "xtick.labelsize": 13.5,
        "ytick.labelsize": 13.5,
        "legend.fontsize": 14,
    }
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--finetune-root",
        type=Path,
        required=True,
        help="Root containing the five-fold fine-tuning histories.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for the curves and fold summary.",
    )
    return parser.parse_args()


def _mode_dirs(root: Path) -> dict[tuple[str, str], Path]:
    directories: dict[tuple[str, str], Path] = {}
    for task_dir in (root / "danenberg" / "finetune").glob("*__*"):
        dataset, feature = task_dir.name.split("__", 1)
        directories[(dataset, feature)] = task_dir
    for task_dir in (root / "cords" / "finetune").glob("*__*"):
        dataset, feature = task_dir.name.split("__", 1)
        if feature != "DX.name":
            directories[(dataset, feature)] = task_dir
    dx_dir = (
        root
        / "cords_DX_only_11451_fallback"
        / "finetune"
        / "cords__DX.name"
    )
    if dx_dir.exists():
        directories[("cords", "DX.name")] = dx_dir
    return directories


def _load_histories(task_dir: Path) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for path in sorted(task_dir.glob("fold_*_history.csv")):
        frame = pd.read_csv(path)
        frame["fold"] = int(path.stem.split("_")[1])
        rows.append(frame)
    if not rows:
        raise FileNotFoundError(f"No fold histories in {task_dir}")
    return pd.concat(rows, ignore_index=True)


def _plot_curves(
    histories: dict[tuple[str, str], pd.DataFrame],
    output: Path,
) -> None:
    endpoints = sorted(
        histories,
        key=lambda key: ENDPOINT_ORDER.get(key, len(ENDPOINT_ORDER)),
    )
    figure, axes = plt.subplots(4, 2, figsize=(10.5, 14), sharex=False)
    axes = axes.ravel()
    for axis, (dataset, feature) in zip(axes, endpoints):
        frame = histories[(dataset, feature)].copy()
        frame["epoch_number"] = frame["epoch"].astype(int) + 1
        grouped = frame.groupby("epoch_number")
        train_mean = grouped["train_loss"].mean()
        train_std = grouped["train_loss"].std(ddof=1).fillna(0.0)
        monitor_mean = grouped["monitor_loss"].mean()
        monitor_std = grouped["monitor_loss"].std(ddof=1).fillna(0.0)
        epochs = train_mean.index.to_numpy()
        axis.plot(epochs, train_mean, color="#333333", label="Training loss")
        axis.fill_between(
            epochs,
            train_mean - train_std,
            train_mean + train_std,
            color="#333333",
            alpha=0.15,
        )
        axis.plot(epochs, monitor_mean, color="#2a6fbb", label="Monitoring loss")
        axis.fill_between(
            epochs,
            monitor_mean - monitor_std,
            monitor_mean + monitor_std,
            color="#2a6fbb",
            alpha=0.15,
        )
        axis.axvline(3, color="#c44e52", linestyle=":", linewidth=1.2)
        axis.set_title(
            ENDPOINT_LABELS.get(
                (dataset, feature),
                f"{dataset}: {feature}",
            ),
            fontsize=16.5,
            weight="semibold",
        )
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Loss")
        axis.grid(alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes[len(endpoints):]:
        axis.axis("off")
    handles = [
        Line2D([], [], color="#333333", label="Training loss"),
        Line2D([], [], color="#2a6fbb", label="Monitoring loss"),
        Patch(facecolor="#555555", alpha=0.2, label="Between-fold SD"),
        Line2D(
            [],
            [],
            color="#c44e52",
            linestyle=":",
            label="Encoder unfreezing",
        ),
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.025),
        fontsize=14,
    )
    figure.suptitle(
        "Nine-crop fine-tuning loss trajectories",
        y=1.06,
        weight="bold",
        fontsize=20,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def _summaries(
    histories: dict[tuple[str, str], pd.DataFrame],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (dataset, feature), frame in sorted(histories.items()):
        for fold, fold_frame in frame.groupby("fold"):
            best_index = fold_frame["monitor_loss"].astype(float).idxmin()
            best = fold_frame.loc[best_index]
            rows.append(
                {
                    "dataset": dataset,
                    "feature": feature,
                    "fold": int(fold),
                    "epochs": int(len(fold_frame)),
                    "best_epoch_zero_based": int(best["epoch"]),
                    "best_epoch_one_based": int(best["epoch"]) + 1,
                    "best_monitor_loss": float(best["monitor_loss"]),
                    "final_train_loss": float(fold_frame["train_loss"].iloc[-1]),
                    "total_epoch_seconds": float(
                        fold_frame["epoch_seconds"].sum()
                    ),
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history_paths = _mode_dirs(args.finetune_root)
    if not history_paths:
        raise FileNotFoundError(
            f"No fine-tuning histories were found under {args.finetune_root}"
        )
    histories = {
        key: _load_histories(path)
        for key, path in history_paths.items()
    }
    summary = _summaries(histories)
    summary.to_csv(args.output_dir / "fold_training_summary.csv", index=False)
    _plot_curves(histories, args.output_dir / "nine_crop_training_curves")
    print(f"Training-curve analysis written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
