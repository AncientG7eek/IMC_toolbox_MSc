"""Persistence helpers for EDoctor prediction probabilities."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .schema import EdoctorSchema


def save_probability_archive(
    records: list[dict[str, Any]],
    schema: EdoctorSchema,
    path: Path,
) -> Path:
    """Save sample IDs, folds, labels, and per-feature probabilities."""

    if not records:
        raise ValueError("Cannot save an empty EDoctor probability archive.")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "sample_id": np.asarray(
            [str(record["sample_id"]) for record in records],
            dtype=str,
        ),
        "fold": np.asarray(
            [int(record.get("fold", -1)) for record in records],
            dtype=np.int64,
        ),
    }
    if any("training_fold" in record for record in records):
        payload["training_fold"] = np.asarray(
            [int(record.get("training_fold", -1)) for record in records],
            dtype=np.int64,
        )
    for feature in schema.feature_names:
        payload[f"classes_{feature}"] = np.asarray(
            schema.features[feature].classes,
            dtype=str,
        )
        payload[f"actual_{feature}"] = np.asarray(
            [
                str(record.get(f"actual_{feature}", "") or "")
                for record in records
            ],
            dtype=str,
        )
        payload[f"predicted_{feature}"] = np.asarray(
            [
                str(record.get(f"predicted_{feature}", "") or "")
                for record in records
            ],
            dtype=str,
        )
        probability_key = f"__probabilities_{feature}"
        payload[f"probabilities_{feature}"] = np.asarray(
            [record[probability_key] for record in records],
            dtype=np.float32,
        )

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}-",
        suffix=".npz",
        dir=path.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        with temporary_path.open("wb") as handle:
            np.savez_compressed(handle, **payload)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path
