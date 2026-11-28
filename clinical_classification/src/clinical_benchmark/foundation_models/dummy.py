"""Tiny foundation-model adapter used by tests and smoke runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import tifffile

from clinical_benchmark.foundation_models.base import (
    FoundationModelAdapter,
    FoundationModelSpec,
    FoundationRuntime,
)


class _DummyEncoder(torch.nn.Module):
    def __init__(self, embedding_dim: int = 4) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.conv = torch.nn.Conv2d(1, 4, kernel_size=3, padding=1)
        self.pool = torch.nn.AdaptiveAvgPool2d((1, 1))
        self.projection = torch.nn.Linear(4, embedding_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4:
            raise ValueError(
                f"Expected B x C x H x W images, got {tuple(images.shape)}."
            )
        # The dummy model is channel-agnostic: average channels first.
        x = images.mean(dim=1, keepdim=True)
        x = torch.relu(self.conv(x))
        x = self.pool(x).flatten(1)
        return self.projection(x)


class DummyFoundationAdapter(FoundationModelAdapter):
    """Deterministic adapter for tests and end-to-end smoke checks."""

    name = "dummy"

    def load_runtime(
        self,
        spec: FoundationModelSpec,
        benchmark_config: Any,
    ) -> FoundationRuntime:
        options = dict(spec.options)
        image_roots = options.get("image_roots", {})
        base_dir = Path(
            getattr(benchmark_config, "config_path", ".")
        ).expanduser().parent

        def resolve(value: object) -> str:
            path = Path(str(value)).expanduser()
            if not path.is_absolute():
                path = (base_dir / path).resolve()
            return str(path)

        image_roots = {
            split: (
                {
                    dataset: resolve(path)
                    for dataset, path in value.items()
                }
                if isinstance(value, dict)
                else resolve(value)
            )
            for split, value in image_roots.items()
        }
        return FoundationRuntime(
            adapter=self,
            spec=spec,
            panel_config=options.get("panel_config"),
            tokenizer_config=options.get("tokenizer_config"),
            data_config=dict(getattr(benchmark_config, "image_data_config", {})),
            options={**options, "image_roots": image_roots},
        )

    def load_model(
        self,
        runtime: FoundationRuntime,
        device: torch.device,
    ) -> torch.nn.Module:
        embedding_dim = int(
            runtime.spec.embedding_dim
            or runtime.options.get("embedding_dim", 4)
        )
        return _DummyEncoder(embedding_dim=embedding_dim).to(device)

    def embedding_dim(self, model: torch.nn.Module) -> int:
        return int(model.embedding_dim)

    def list_images(
        self,
        runtime: FoundationRuntime,
        split: str,
        dataset: str,
    ) -> dict[str, Path]:
        roots = runtime.options.get("image_roots", {})
        split_root = roots.get(split, roots.get("train", ""))
        if isinstance(split_root, dict):
            split_root = split_root.get(dataset, "")
        root = Path(split_root).expanduser()
        if not root.is_dir():
            raise FileNotFoundError(
                f"Dummy image root for split {split!r} not found: {root}"
            )
        images = {}
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in {
                ".tif",
                ".tiff",
                ".npy",
            }:
                images[path.stem] = path
        return images

    def load_image(
        self,
        runtime: FoundationRuntime,
        split: str,
        dataset: str,
        image_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        path = self.list_images(runtime, split, dataset)[
            Path(image_name).stem
        ]
        if path.suffix.lower() == ".npy":
            array = np.load(path)
        else:
            array = tifffile.imread(path)
        if array.ndim == 2:
            array = array[None, ...]
        tensor = torch.as_tensor(array, dtype=torch.float32)
        return tensor, torch.arange(tensor.shape[0])

    def encode(
        self,
        model: torch.nn.Module,
        images: torch.Tensor,
        channel_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        return model(images)
