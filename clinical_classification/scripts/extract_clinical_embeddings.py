#!/usr/bin/env python3
"""Extract full spatial foundation-model patch embeddings for one dataset."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from clinical_benchmark.config import BenchmarkConfig
from clinical_benchmark.data import ImageBagStore
from clinical_benchmark.engine import (
    load_encoder,
    load_runtime_config,
    resolve_device,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--embedding-batch-size", type=int, default=64)
    parser.add_argument("--file-extension", default="tiff")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _atomic_save(array: np.ndarray, path: Path) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}-", suffix=".npy", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        np.save(temporary, array)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    args = _parse_args()
    config = BenchmarkConfig.load(args.config)
    runtime = load_runtime_config(config)
    device = resolve_device(args.device)
    encoder = load_encoder(config, runtime, device)
    encoder.model.eval()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise ValueError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        for path in output_dir.iterdir():
            if path.is_file() and path.suffix in {".npy", ".csv"}:
                path.unlink()

    store = ImageBagStore(
        runtime,
        args.dataset,
        data_config_overrides={
            "file_extension": args.file_extension,
        },
    )

    for split in ("train", "test"):
        batch_index = 0
        pending_embeddings: list[np.ndarray] = []
        pending_metadata: list[dict[str, object]] = []

        def flush() -> None:
            nonlocal batch_index, pending_embeddings, pending_metadata
            if not pending_embeddings:
                return
            embeddings = np.concatenate(pending_embeddings, axis=0).astype(
                np.float32, copy=False
            )
            stem = (
                f"{args.model_name}_{split}_image_patches_embeddings_"
                f"batch_{batch_index}"
            )
            _atomic_save(embeddings, output_dir / f"{stem}.npy")
            pd.DataFrame(pending_metadata).to_csv(
                output_dir
                / f"{args.model_name}_{split}_image_patches_metadata_batch_{batch_index}.csv",
                index=False,
            )
            batch_index += 1
            pending_embeddings = []
            pending_metadata = []

        image_names = sorted(store.images[split])
        for image_name in tqdm(
            image_names,
            desc=f"{args.dataset}/{split}",
            unit="image",
        ):
            image, channel_ids = store.get(image_name, split)
            image_path = store.images[split][image_name]
            height, width = image.shape[-2:]
            crops = []
            metadata = []
            for top in range(0, height - args.crop_size + 1, args.crop_size):
                for left in range(0, width - args.crop_size + 1, args.crop_size):
                    crops.append(
                        image[
                            :,
                            top : top + args.crop_size,
                            left : left + args.crop_size,
                        ]
                    )
                    metadata.append(
                        {
                            "img_path": str(image_path),
                            "panel": args.dataset,
                            "coords0": f"({top}, {left})",
                            "coords1": f"({top + args.crop_size}, {left + args.crop_size})",
                        }
                    )
            for start in range(0, len(crops), args.embedding_batch_size):
                crop_batch = torch.stack(crops[start : start + args.embedding_batch_size])
                crop_batch = crop_batch.to(device=device, dtype=torch.float32)
                channels = None
                if channel_ids is not None:
                    channels = channel_ids.to(device).unsqueeze(0).expand(
                        crop_batch.shape[0], -1
                    )
                with torch.inference_mode():
                    encoded = encoder.adapter.encode(
                        encoder.model,
                        crop_batch,
                        channels,
                    )
                pending_embeddings.append(encoded.cpu().numpy())
                pending_metadata.extend(
                    metadata[start : start + args.embedding_batch_size]
                )
                if sum(len(value) for value in pending_embeddings) >= 2048:
                    flush()
        flush()


if __name__ == "__main__":
    main()
