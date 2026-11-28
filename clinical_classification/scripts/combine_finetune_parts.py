#!/usr/bin/env python3
"""Combine per-endpoint fine-tuning outputs into one benchmark result."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", default="finetune")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    parts_root = args.parts_root.resolve()
    output_mode = (args.output_dir / args.mode).resolve()
    if output_mode.exists() and any(output_mode.iterdir()):
        if not args.overwrite:
            raise SystemExit(
                f"Output is not empty: {output_mode}. Use --overwrite."
            )
        shutil.rmtree(output_mode)
    output_mode.mkdir(parents=True, exist_ok=True)

    metric_paths = sorted(parts_root.glob(f"*/{args.mode}/fold_metrics.csv"))
    if len(metric_paths) != 7:
        raise SystemExit(
            f"Expected 7 completed endpoints, found {len(metric_paths)}."
        )

    frames = []
    copied = 0
    for metric_path in metric_paths:
        frames.append(pd.read_csv(metric_path))
        for task_dir in metric_path.parent.iterdir():
            if task_dir.is_dir():
                target = output_mode / task_dir.name
                if target.exists():
                    shutil.rmtree(target)
                shutil.copytree(task_dir, target)
                copied += 1

    combined = pd.concat(frames, ignore_index=True)
    duplicate_mask = combined.duplicated(["dataset", "feature", "fold"], keep=False)
    if duplicate_mask.any():
        raise SystemExit("Duplicate dataset/feature/fold results found.")
    combined = combined.sort_values(
        ["dataset", "feature", "fold"], kind="stable"
    )
    combined.to_csv(output_mode / "fold_metrics.csv", index=False)
    print(
        f"Combined {len(metric_paths)} endpoints and {copied} task directories "
        f"into {output_mode}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
