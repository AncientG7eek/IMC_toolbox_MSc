#!/usr/bin/env python3
"""Plot backbone/head mean macro-F1 with fold-standard-deviation overlay."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch


MEAN_COLUMN = "avg_mean_macro_f1"
STD_COLUMN = "avg_macro_f1_std"
REQUIRED_COLUMNS = {
    "backbone",
    "mode",
    "head",
    MEAN_COLUMN,
    STD_COLUMN,
}
FROZEN_BACKGROUND = "#dceeff"
FINETUNED_BACKGROUND = "#ffe5c7"


def _resolve_table(path: Path) -> Path:
    path = path.expanduser().resolve()
    if path.is_dir():
        path = path / "backbone_head_aggregate_summary.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _load_table(path: Path, source: str) -> pd.DataFrame:
    path = _resolve_table(path)
    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(
            f"{path} is missing required columns: {', '.join(sorted(missing))}"
        )
    frame = frame.copy()
    frame["source"] = source
    frame["input_file"] = str(path)
    frame[MEAN_COLUMN] = pd.to_numeric(frame[MEAN_COLUMN], errors="coerce")
    frame[STD_COLUMN] = pd.to_numeric(frame[STD_COLUMN], errors="coerce")
    return frame


def _mode_color(source: str, mode: object) -> str | None:
    del source
    normalized = str(mode).strip().casefold()
    if normalized.startswith("finetun"):
        return FINETUNED_BACKGROUND
    if normalized.startswith("frozen"):
        return FROZEN_BACKGROUND
    return None


def build_comparison_table(
    classical_input: Path | None,
    neural_input: Path | None,
) -> pd.DataFrame:
    """Load and combine aggregate tables in descending mean macro-F1 order."""

    frames: list[pd.DataFrame] = []
    if classical_input is not None:
        frames.append(_load_table(classical_input, "classical"))
    if neural_input is not None:
        frames.append(_load_table(neural_input, "neural"))
    if not frames:
        raise ValueError("At least one input table is required.")

    combined = pd.concat(frames, ignore_index=True)
    combined["mode"] = combined["mode"].fillna("unknown").astype(str)
    combined["head"] = combined["head"].fillna("unknown").astype(str)
    combined["backbone"] = combined["backbone"].fillna("unknown").astype(str)
    uses_backbone = combined["mode"].map(
        lambda mode: str(mode).casefold().startswith(("frozen", "finetun"))
    )
    combined.loc[~uses_backbone, "backbone"] = pd.NA
    combined["plot_label"] = [
        "\n".join(part for part in (backbone, mode, head) if pd.notna(part))
        for backbone, mode, head in zip(
            combined["backbone"],
            combined["mode"],
            combined["head"],
        )
    ]
    combined = combined.sort_values(
        [MEAN_COLUMN, "backbone", "mode", "head"],
        ascending=[False, True, True, True],
        na_position="last",
        kind="stable",
    ).reset_index(drop=True)
    combined["plot_position"] = range(len(combined))
    combined["background_color"] = [
        _mode_color(source, mode)
        for source, mode in zip(combined["source"], combined["mode"])
    ]
    return combined


def plot_comparison(
    table: pd.DataFrame,
    output_path: Path,
    *,
    title: str = "Backbone and head comparison: mean macro-F1",
    dpi: int = 300,
    show: bool = False,
) -> tuple[Path, Path]:
    """Render the bar plot and save its sorted plotting data."""

    if table.empty:
        raise ValueError("The combined result table is empty.")
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    positions = table["plot_position"].to_numpy()
    means = table[MEAN_COLUMN].to_numpy()
    standard_deviations = table[STD_COLUMN].to_numpy()
    figure_width = max(14.0, 0.62 * len(table))
    figure, axis = plt.subplots(figsize=(figure_width, 8.5))

    for position, color in zip(positions, table["background_color"]):
        if color is not None:
            axis.axvspan(
                position - 0.5,
                position + 0.5,
                color=color,
                alpha=0.85,
                linewidth=0,
                zorder=0,
            )

    bars = axis.bar(
        positions,
        means,
        width=0.72,
        color="#455a64",
        edgecolor="#263238",
        linewidth=0.5,
        zorder=2,
        label="Mean macro-F1",
    )
    standard_line = axis.plot(
        positions,
        standard_deviations,
        color="#c0392b",
        marker="o",
        markersize=4,
        linewidth=1.6,
        zorder=3,
        label="Fold standard deviation of macro-F1",
    )[0]

    for bar, mean in zip(bars, means):
        if pd.notna(mean):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.008,
                f"{mean:.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=90,
            )

    axis.set_xticks(positions)
    axis.set_xticklabels(
        table["plot_label"],
        rotation=55,
        ha="right",
        fontsize=7.5,
    )
    axis.set_ylabel("Macro-F1")
    maximum = float(table[MEAN_COLUMN].max())
    axis.set_ylim(0, min(1.0, max(0.1, maximum + 0.10)))
    axis.set_title(title, fontsize=13, pad=14)
    axis.grid(axis="y", color="#b0bec5", alpha=0.45, linewidth=0.6, zorder=1)
    axis.set_axisbelow(True)
    axis.margins(x=0.01)
    axis.legend(
        handles=[
            bars,
            standard_line,
            Patch(
                facecolor=FROZEN_BACKGROUND,
                label="Frozen embeddings background",
            ),
            Patch(
                facecolor=FINETUNED_BACKGROUND,
                label="Fine-tuned embeddings background",
            ),
        ],
        loc="upper right",
        frameon=True,
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")

    data_path = output_path.with_name(f"{output_path.stem}_data.csv")
    table.to_csv(data_path, index=False)
    if show:
        plt.show()
    plt.close(figure)
    return output_path, data_path


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    clinical_root = root / "clinical_benchmark"
    parser = argparse.ArgumentParser(
        description=(
            "Combine classical and neural backbone/head aggregate tables and "
            "plot mean macro-F1 with a standard-deviation line."
        )
    )
    parser.add_argument(
        "--classical-input",
        type=Path,
        default=(
            clinical_root
            / "classical/results/full/603_Conv/"
            "backbone_head_aggregate_summary.csv"
        ),
        help="Classical backbone/head aggregate CSV or containing directory.",
    )
    parser.add_argument(
        "--neural-input",
        type=Path,
        default=clinical_root / "results/backbone_head_aggregate_summary.csv",
        help="Neural backbone/head aggregate CSV or containing directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            root
            / "clinical_benchmark/analysis/figures/"
            "backbone_head_macro_f1.png"
        ),
    )
    parser.add_argument(
        "--title",
        default="Backbone and head comparison: mean macro-F1",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = _parse_args(argv)
    table = build_comparison_table(
        args.classical_input,
        args.neural_input,
    )
    plot_path, data_path = plot_comparison(
        table,
        args.output,
        title=args.title,
        dpi=args.dpi,
        show=args.show,
    )
    print(f"Plot: {plot_path}")
    print(f"Plot data: {data_path}")


if __name__ == "__main__":
    main()
