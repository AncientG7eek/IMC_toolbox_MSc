#!/usr/bin/env python3
"""Analyze the five-fold frozen full-crop versus nine-crop experiment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_RESULTS_DIR = Path(__file__).resolve().parent
if str(_RESULTS_DIR) not in sys.path:
    sys.path.insert(0, str(_RESULTS_DIR))

import analyze_limited_results as base


COMPARISONS = {
    "frozen_full5_abmil_vs_frozen9_abmil": (
        "frozen_full5_abmil",
        "frozen9_abmil",
    ),
    "frozen_full5_logreg_vs_frozen9_logreg": (
        "frozen_full5_logreg",
        "frozen9_logreg",
    ),
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nine-root",
        type=Path,
        default=Path(
            "/raid_encrypted/immucan/kacpie/clinical_results/"
            "603_Conv_frozen_src_9crop_5fold_20261127"
        ),
    )
    parser.add_argument(
        "--full-root",
        type=Path,
        default=Path(
            "/raid_encrypted/immucan/kacpie/clinical_results/"
            "603_Conv_frozen_src_fullcrop_5fold_20261128"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_RESULTS_DIR / "analysis_crop_effect_20261128",
    )
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261128)
    return parser.parse_args()


def _build_records(
    nine_root: Path,
    full_root: Path,
) -> dict[tuple[str, str, str], dict[str, object]]:
    records: dict[tuple[str, str, str], dict[str, object]] = {}
    for head, nine_model, full_model in (
        ("logreg", "frozen9_logreg", "frozen_full5_logreg"),
        ("gated_abmil", "frozen9_abmil", "frozen_full5_abmil"),
    ):
        base._add_sources(records, nine_model, nine_root / head / "frozen")
        base._add_sources(records, full_model, full_root / head / "frozen")
    return records


def _model_overall(summary: pd.DataFrame) -> pd.DataFrame:
    grouped = summary.groupby(["model", "metric"])
    table = (
        grouped["mean"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(
            columns={
                "mean": "mean_across_endpoints",
                "std": "std_across_endpoints",
            }
        )
        .merge(
            grouped.size().rename("n_endpoints").reset_index(),
            on=["model", "metric"],
        )
    )
    return table


def _crop_heatmap(summary: pd.DataFrame, output: Path) -> None:
    values = summary[summary["metric"] == "macro_f1"].copy()
    values["endpoint"] = [
        base._endpoint_label(dataset, feature)
        for dataset, feature in values[["dataset", "feature"]].itertuples(
            index=False
        )
    ]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True)
    for axis, suffix, title in (
        (axes[0], "logreg", "Frozen LogReg"),
        (axes[1], "abmil", "Frozen ABMIL"),
    ):
        nine_model = f"frozen9_{suffix}"
        full_model = f"frozen_full5_{suffix}"
        matrix = values[
            values["model"].isin([nine_model, full_model])
        ].pivot_table(
            index="endpoint",
            columns="model",
            values="mean",
        )
        matrix = matrix.reindex(columns=[nine_model, full_model])
        matrix["delta"] = matrix[full_model] - matrix[nine_model]
        matrix = matrix.sort_index()
        image = axis.imshow(
            matrix[["delta"]].to_numpy(dtype=float),
            aspect="auto",
            cmap="RdBu_r",
            vmin=-0.12,
            vmax=0.12,
        )
        axis.set_xticks([0])
        axis.set_xticklabels(["Full − nine"], fontsize=8)
        axis.set_title(title, fontsize=10, weight="bold")
        axis.set_yticks(np.arange(len(matrix.index)))
        axis.set_yticklabels(matrix.index, fontsize=8)
        for row in range(matrix.shape[0]):
            delta = matrix["delta"].iloc[row]
            axis.text(
                0,
                row,
                f"{delta:+.3f}",
                ha="center",
                va="center",
                color="black",
                fontsize=7,
            )
        figure.colorbar(image, ax=axis, label="Δ macro-F1")
    figure.suptitle(
        "Effect of using all crops instead of central nine crops",
        weight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def _fold_scatter(
    records: dict[tuple[str, str, str], dict[str, object]],
    output: Path,
) -> None:
    rows: list[pd.DataFrame] = []
    for (model, dataset, feature), record in records.items():
        frame = record["fold_metrics"][["fold", "macro_f1"]].copy()
        frame["model"] = model
        frame["dataset"] = dataset
        frame["feature"] = feature
        rows.append(frame)
    values = pd.concat(rows, ignore_index=True)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True)
    for axis, suffix in ((axes[0], "logreg"), (axes[1], "abmil")):
        nine_model = f"frozen9_{suffix}"
        full_model = f"frozen_full5_{suffix}"
        subset = values[values["model"].isin([nine_model, full_model])]
        wide = subset.pivot_table(
            index=["dataset", "feature", "fold"],
            columns="model",
            values="macro_f1",
        ).reset_index()
        for (dataset, feature), group in wide.groupby(["dataset", "feature"]):
            axis.scatter(
                group[nine_model],
                group[full_model],
                label=base._endpoint_label(dataset, feature),
                alpha=0.8,
                s=30,
            )
        lower = float(
            np.nanmin(wide[[nine_model, full_model]].to_numpy(dtype=float))
        )
        upper = float(
            np.nanmax(wide[[nine_model, full_model]].to_numpy(dtype=float))
        )
        axis.plot(
            [lower, upper],
            [lower, upper],
            color="black",
            linewidth=1,
            linestyle="--",
        )
        axis.set_title("Frozen LogReg" if suffix == "logreg" else "Frozen ABMIL")
        axis.set_xlabel("Nine-crop macro-F1")
        axis.set_ylabel("Full-crop macro-F1")
        axis.grid(alpha=0.2)
    axes[0].legend(fontsize=7, frameon=False)
    figure.suptitle("Paired fold-level crop effect", weight="bold")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def _write_report(
    output: Path,
    overall: pd.DataFrame,
    patient: pd.DataFrame,
) -> None:
    lines = [
        "# Frozen crop-effect analysis",
        "",
        "All comparisons use identical patient-level five-fold splits. "
        "Positive differences mean that all crops performed better than "
        "central nine crops.",
        "",
        "## Overall random-effects effects",
        "",
        "| Head | Metric | Pooled full − nine | 95% CI | p | I² |",
        "|---|---|---:|---:|---:|---:|",
    ]
    selected = overall[
        (overall["dataset"] == "all")
        & overall["comparison"].isin(COMPARISONS)
    ]
    for row in selected.itertuples(index=False):
        head = "ABMIL" if "abmil" in row.comparison else "LogReg"
        lines.append(
            f"| {head} | {row.metric} | {row.pooled_delta:+.3f} | "
            f"[{row.ci95_low:+.3f}, {row.ci95_high:+.3f}] | "
            f"{row.p_value:.4f} | {row.i2:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## Endpoint results",
            "",
            "| Comparison | Endpoint | Δ macro-F1 [95% CI] | Holm p | "
            "Δ AUROC [95% CI] | Holm p |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for comparison in COMPARISONS:
        for dataset in sorted(
            set(
                patient.loc[
                    patient["comparison"] == comparison, "dataset"
                ]
            )
        ):
            task = patient[
                (patient["comparison"] == comparison)
                & (patient["dataset"] == dataset)
            ]
            for feature in sorted(task["feature"].unique()):
                rows = task[task["feature"] == feature].set_index("metric")
                if "macro_f1" not in rows.index or "auc" not in rows.index:
                    continue
                f1 = rows.loc["macro_f1"]
                auc = rows.loc["auc"]
                head = "ABMIL" if "abmil" in comparison else "LogReg"
                lines.append(
                    f"| {head} | {base._endpoint_label(dataset, feature)} | "
                    f"{f1['delta']:+.3f} "
                    f"[{f1['bootstrap_ci95_low']:+.3f}, "
                    f"{f1['bootstrap_ci95_high']:+.3f}] | "
                    f"{f1['holm_p']:.3f} | "
                    f"{auc['delta']:+.3f} "
                    f"[{auc['bootstrap_ci95_low']:+.3f}, "
                    f"{auc['bootstrap_ci95_high']:+.3f}] | "
                    f"{auc['holm_p']:.3f} |"
                )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Patient bootstrap intervals measure patient-sampling uncertainty. "
            "Paired permutation p-values are corrected with Holm across the "
            "seven endpoints within each head and metric.",
            "",
        ]
    )
    (output / "analysis_report.md").write_text("\n".join(lines))


def main() -> int:
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base.COMPARISONS = COMPARISONS
    base.MODEL_LABELS.update(
        {
            "frozen_full5_logreg": "Frozen full-crop LogReg",
            "frozen_full5_abmil": "Frozen full-crop ABMIL",
        }
    )
    records = _build_records(args.nine_root, args.full_root)
    manifest, summary, patient_metrics = base._summary_tables(records)
    model_overall = _model_overall(summary)
    paired_folds = base._paired_fold_table(records)
    patient = base._patient_comparisons(
        records,
        args.bootstrap,
        args.permutations,
        args.seed,
    )
    overall = base._overall_effects(paired_folds)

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
    patient.to_csv(args.output_dir / "paired_patient_tests.csv", index=False)
    overall.to_csv(args.output_dir / "overall_meta_analysis.csv", index=False)

    figures = args.output_dir / "figures"
    for comparison, suffix in (
        ("frozen_full5_abmil_vs_frozen9_abmil", "abmil"),
        ("frozen_full5_logreg_vs_frozen9_logreg", "logreg"),
    ):
        for metric in ("macro_f1", "auc"):
            base._forest_plot(
                patient,
                overall,
                comparison,
                metric,
                figures / f"crop_forest_{suffix}_{metric}",
            )
    _crop_heatmap(summary, figures / "crop_effect_macro_f1_heatmap")
    _fold_scatter(records, figures / "crop_paired_fold_macro_f1")
    _write_report(args.output_dir, overall, patient)
    print(f"Crop analysis written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
