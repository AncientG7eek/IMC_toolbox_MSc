"""Compare known-tissue EDoctor and matched ABMIL Grade controls."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from clinical_benchmark.engine import _paired_delta_statistics

from .compare import _atomic_csv, holm_adjust


INTERNAL_SCOPES = {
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

CONTROL_EXPERIMENTS = {
    "binary": {
        "all": {
            "flat": "603_Conv_edoctor_aligned_binary_flat",
            "shared": "603_Conv_edoctor_aligned_binary_shared",
            "conditional": "603_Conv_edoctor_aligned_binary_conditional",
            "shared_known_tissue": (
                "603_Conv_edoctor_known_tissue_shared_binary"
            ),
            "gated_abmil": "603_Conv_grade_abmil_binary_all",
            "gated_abmil_multitask": (
                "603_Conv_grade_abmil_multitask_binary_all"
            ),
        },
        "danenberg": {
            "gated_abmil": "603_Conv_grade_abmil_binary_danenberg",
            "gated_abmil_multitask": (
                "603_Conv_grade_abmil_multitask_binary_danenberg"
            ),
        },
        "cords": {
            "gated_abmil": "603_Conv_grade_abmil_binary_cords",
            "gated_abmil_multitask": (
                "603_Conv_grade_abmil_multitask_binary_cords"
            ),
        },
    },
    "grade3": {
        "all": {
            "flat": "603_Conv_edoctor_aligned_grade3_flat",
            "shared": "603_Conv_edoctor_aligned_grade3_shared",
            "conditional": "603_Conv_edoctor_aligned_grade3_conditional",
            "shared_known_tissue": (
                "603_Conv_edoctor_known_tissue_shared_grade3"
            ),
            "gated_abmil": "603_Conv_grade_abmil_grade3_all",
            "gated_abmil_multitask": (
                "603_Conv_grade_abmil_multitask_grade3_all"
            ),
        },
        "danenberg": {
            "gated_abmil": "603_Conv_grade_abmil_grade3_danenberg",
            "gated_abmil_multitask": (
                "603_Conv_grade_abmil_multitask_grade3_danenberg"
            ),
        },
        "cords": {
            "gated_abmil": "603_Conv_grade_abmil_grade3_cords",
            "gated_abmil_multitask": (
                "603_Conv_grade_abmil_multitask_grade3_cords"
            ),
        },
    },
}

PAIRS = {
    "all": (
        ("shared", "shared_known_tissue"),
        ("flat", "shared_known_tissue"),
        ("flat", "gated_abmil"),
        ("shared", "gated_abmil"),
        ("conditional", "gated_abmil"),
        ("shared_known_tissue", "gated_abmil"),
        ("flat", "gated_abmil_multitask"),
        ("shared", "gated_abmil_multitask"),
        ("shared_known_tissue", "gated_abmil_multitask"),
        ("gated_abmil", "gated_abmil_multitask"),
    ),
    "danenberg": (
        ("flat", "gated_abmil"),
        ("shared", "gated_abmil"),
        ("conditional", "gated_abmil"),
        ("flat", "gated_abmil_multitask"),
        ("shared", "gated_abmil_multitask"),
        ("gated_abmil", "gated_abmil_multitask"),
    ),
    "cords": (
        ("flat", "gated_abmil"),
        ("shared", "gated_abmil"),
        ("conditional", "gated_abmil"),
        ("flat", "gated_abmil_multitask"),
        ("shared", "gated_abmil_multitask"),
        ("gated_abmil", "gated_abmil_multitask"),
    ),
}

METRICS = ("accuracy", "macro_f1", "auc", "average_precision")


def _load_fold_metrics(
    roots: dict[str, Path],
    experiment: str,
) -> pd.DataFrame:
    for root in roots.values():
        path = root / "results" / experiment / "frozen" / "fold_metrics.csv"
        if path.is_file():
            return pd.read_csv(path)
    raise FileNotFoundError(f"No fold metrics found for {experiment}")


def build_grade_control_comparison(
    suite_root: Path,
    *,
    internal_suite: Path,
    seed: int = 42,
) -> pd.DataFrame:
    roots = {
        "internal": internal_suite.expanduser().resolve(),
        "control": suite_root.expanduser().resolve(),
    }
    rows = []
    for target, scopes in INTERNAL_SCOPES.items():
        for scope, internal_experiments in scopes.items():
            experiments = {
                **internal_experiments,
                **CONTROL_EXPERIMENTS[target][scope],
            }
            loaded = {
                model: _load_fold_metrics(roots, experiment)
                for model, experiment in experiments.items()
            }
            for left_name, right_name in PAIRS[scope]:
                left = loaded[left_name]
                right = loaded[right_name]
                paired = left.merge(
                    right,
                    on="fold",
                    suffixes=("_left", "_right"),
                )
                if paired.empty:
                    raise ValueError(
                        f"No matched folds for {target}/{scope}: "
                        f"{left_name} vs {right_name}"
                    )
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
        ["target", "scope", "metric"],
        sort=False,
    ):
        adjusted = holm_adjust(group["paired_signflip_p"].tolist())
        result.loc[group.index, "p_value_holm"] = adjusted
    return result


def build_grade_control_model_summary(
    suite_root: Path,
    *,
    internal_suite: Path,
) -> pd.DataFrame:
    roots = {
        "internal": internal_suite.expanduser().resolve(),
        "control": suite_root.expanduser().resolve(),
    }
    rows = []
    for target, scopes in INTERNAL_SCOPES.items():
        for scope, internal_experiments in scopes.items():
            experiments = {
                **internal_experiments,
                **CONTROL_EXPERIMENTS[target][scope],
            }
            for model, experiment in experiments.items():
                metrics = _load_fold_metrics(roots, experiment)
                row = {
                    "target": target,
                    "scope": scope,
                    "model": model,
                    "experiment": experiment,
                    "n_folds": int(len(metrics)),
                }
                for metric in METRICS:
                    row[f"mean_{metric}"] = float(metrics[metric].mean())
                    row[f"std_{metric}"] = float(
                        metrics[metric].std(ddof=1)
                    )
                rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite-root",
        type=Path,
        default=Path(
            "clinical_benchmark/results/edoctor_grade_control_aligned"
        ),
    )
    parser.add_argument(
        "--internal-suite",
        type=Path,
        default=Path("clinical_benchmark/results/edoctor_suite"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    comparison = build_grade_control_comparison(
        args.suite_root,
        internal_suite=args.internal_suite,
        seed=args.seed,
    )
    summary = build_grade_control_model_summary(
        args.suite_root,
        internal_suite=args.internal_suite,
    )
    _atomic_csv(
        comparison,
        args.suite_root / "grade_control_comparison.csv",
    )
    _atomic_csv(
        summary,
        args.suite_root / "grade_control_model_summary.csv",
    )
    print(args.suite_root / "grade_control_comparison.csv")


if __name__ == "__main__":
    main()
