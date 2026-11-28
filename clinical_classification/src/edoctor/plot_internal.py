#!/usr/bin/env python3
"""Plot matched internal EDoctor model comparisons."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL_ORDER = ("flat", "shared", "conditional")
SCOPE_ORDER = ("all", "danenberg", "cords")
TARGET_ORDER = ("binary", "grade3")
COLORS = {
    "flat": "#78909c",
    "shared": "#90caf9",
    "conditional": "#ce93d8",
}


def plot_internal(
    summary_path: Path,
    output_path: Path,
    dpi: int = 300,
) -> Path:
    table = pd.read_csv(summary_path)
    figure, axes = plt.subplots(
        len(TARGET_ORDER),
        len(SCOPE_ORDER),
        figsize=(15, 8),
        sharey=True,
    )
    width = 0.24

    for row_index, target in enumerate(TARGET_ORDER):
        for column_index, scope in enumerate(SCOPE_ORDER):
            axis = axes[row_index, column_index]
            subset = table[
                (table["target"] == target) & (table["scope"] == scope)
            ].set_index("model")
            positions = np.arange(len(MODEL_ORDER))
            for model_index, model in enumerate(MODEL_ORDER):
                if model not in subset.index:
                    continue
                row = subset.loc[model]
                axis.bar(
                    model_index,
                    row["mean_macro_f1"],
                    width=0.72,
                    yerr=row["std_macro_f1"],
                    capsize=3,
                    color=COLORS[model],
                    edgecolor="#455a64",
                    linewidth=0.6,
                )
                axis.text(
                    model_index,
                    row["mean_macro_f1"] + row["std_macro_f1"] + 0.01,
                    f"{row['mean_macro_f1']:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
            axis.set_xticks(positions)
            axis.set_xticklabels(MODEL_ORDER, rotation=25, ha="right")
            axis.set_title(f"{target} Grade | {scope}")
            axis.set_ylim(0, 1.0)
            axis.grid(axis="y", alpha=0.25)
            axis.set_axisbelow(True)
            if column_index == 0:
                axis.set_ylabel("Mean Macro-F1 ± fold SD")

    figure.suptitle(
        "EDoctor internal comparison: flat vs shared vs conditional Grade",
        fontsize=14,
    )
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}-",
        suffix=output_path.suffix,
        dir=output_path.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        figure.savefig(temporary_path, dpi=dpi, bbox_inches="tight")
        os.replace(temporary_path, output_path)
    finally:
        plt.close(figure)
        temporary_path.unlink(missing_ok=True)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite-root",
        type=Path,
        default=Path("clinical_benchmark/results/edoctor_suite"),
    )
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    output = plot_internal(
        args.suite_root / "internal_model_summary.csv",
        args.suite_root / "internal_macro_f1.png",
        args.dpi,
    )
    print(output)


if __name__ == "__main__":
    main()
