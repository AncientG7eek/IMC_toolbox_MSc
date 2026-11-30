"""Example adapter for an external ImmuVis installation.

This file is a template, not part of the installed clinical-classification
package. Copy it into the external ImmuVis repository (or add that repository
to ``PYTHONPATH``) and point the benchmark at:

    foundation_model:
      adapter: immuvis_adapter:ImmuVisAdapter

The ImmuVis architecture, pretraining script and weights remain external.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from ruamel.yaml import YAML

from clinical_benchmark.foundation_models.base import (
    FoundationModelAdapter,
    FoundationModelSpec,
    FoundationRuntime,
)
from multiplex_model.data import MultiplexDataset
from multiplex_model.modules import MultiplexAutoencoder
from multiplex_model.utils.configuration import (
    DataConfig,
    DecoderConfig,
    EncoderConfig,
    load_normalization_stats_csv,
)


def _resolve_path(value: object, base_dir: Path) -> str | dict[str, object]:
    if not isinstance(value, (str, Path)):
        if isinstance(value, dict):
            return value
        raise ValueError(
            f"Expected a YAML path or mapping, got {type(value)!r}."
        )
    expanded = os.path.expandvars(str(value))
    if "$" in expanded:
        raise ValueError(
            f"Unresolved environment variable in path: {value}"
        )
    path = Path(expanded).expanduser()
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return str(path)


def _load_yaml(value: object, base_dir: Path) -> dict[str, Any]:
    resolved = _resolve_path(value, base_dir)
    if isinstance(resolved, dict):
        return dict(resolved)
    path = Path(resolved)
    if not path.is_file():
        raise ValueError(f"Configuration not found: {path}")
    yaml = YAML(typ="safe")
    with path.open("r") as handle:
        data = yaml.load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {path}")
    return dict(data)


def _load_yaml_with_base(
    value: object,
    fallback_base: Path,
) -> tuple[dict[str, Any], Path]:
    if isinstance(value, dict):
        return dict(value), fallback_base
    path = Path(str(_resolve_path(value, fallback_base)))
    return _load_yaml(path, fallback_base), path.parent


class ImmuVisAdapter(FoundationModelAdapter):
    """Bridge an external ImmuVis model into the clinical benchmark."""

    name = "immuvis"

    def load_runtime(
        self,
        spec: FoundationModelSpec,
        benchmark_config: Any,
    ) -> FoundationRuntime:
        config_path = spec.config
        if config_path is None:
            raise ValueError(
                "ImmuVis adapter requires foundation_model.config."
            )
        config_path = Path(config_path).expanduser().resolve()
        base_dir = config_path.parent
        yaml = YAML(typ="safe")
        with config_path.open("r") as handle:
            raw = yaml.load(handle) or {}
        if not isinstance(raw, dict):
            raise ValueError(
                f"ImmuVis architecture config must be a mapping: {config_path}"
            )
        if "encoder" not in raw:
            raise ValueError(
                f"{config_path} does not contain an 'encoder' section."
            )

        encoder_config = EncoderConfig(**raw["encoder"]).model_dump()
        decoder_config = (
            DecoderConfig(**raw["decoder"]).model_dump()
            if raw.get("decoder") is not None
            else None
        )

        options = dict(spec.options)
        panel_value = options.get("panel_config") or raw.get("panel_config")
        tokenizer_value = (
            options.get("tokenizer_config")
            or raw.get("tokenizer_config")
        )
        if panel_value is None:
            raise ValueError("ImmuVis panel_config is required.")
        if tokenizer_value is None:
            raise ValueError("ImmuVis tokenizer_config is required.")

        panel_config, panel_base = _load_yaml_with_base(
            panel_value,
            base_dir,
        )
        tokenizer_config = _load_yaml(tokenizer_value, base_dir)

        split_paths = panel_config.get("paths")
        if isinstance(split_paths, dict):
            panel_config["paths"] = {
                split: _resolve_path(value, panel_base)
                for split, value in split_paths.items()
            }
        marker_stats = panel_config.get("marker_stats")
        if isinstance(marker_stats, str):
            stats_path = Path(marker_stats).expanduser()
            if not stats_path.is_absolute():
                stats_path = (panel_base / stats_path).resolve()
            panel_config["marker_stats"] = load_normalization_stats_csv(
                str(stats_path)
            )

        data_raw = dict(raw.get("data_config") or {})
        data_raw.update(
            getattr(benchmark_config, "image_data_config", {}) or {}
        )
        data_config = DataConfig(**data_raw).model_dump()

        return FoundationRuntime(
            adapter=self,
            spec=spec,
            panel_config=panel_config,
            tokenizer_config=tokenizer_config,
            data_config=data_config,
            options={
                **options,
                "encoder_config": encoder_config,
                "decoder_config": decoder_config,
                "datasets": {},
            },
        )

    def load_model(
        self,
        runtime: FoundationRuntime,
        device: torch.device,
    ) -> torch.nn.Module:
        if runtime.spec.checkpoint is None:
            raise ValueError(
                "ImmuVis adapter requires foundation_model.checkpoint."
            )
        tokenizer = runtime.tokenizer_config or {}
        model_config = (
            {
                "num_channels": len(tokenizer),
                "encoder_config": runtime.options["encoder_config"],
                "decoder_config": runtime.options["decoder_config"],
            }
            if runtime.options.get("decoder_config") is not None
            else None
        )
        checkpoint = torch.load(
            runtime.spec.checkpoint,
            map_location="cpu",
            weights_only=False,
        )
        model = MultiplexAutoencoder.load_from_checkpoint(
            checkpoint,
            model_config=model_config,
            strict=True,
        )
        for module in model.modules():
            if hasattr(module, "gradient_checkpointing"):
                module.gradient_checkpointing = True
        model.decoder = None
        return model.to(device)

    def embedding_dim(self, model: torch.nn.Module) -> int:
        return int(model.latent_dim)

    def _dataset(
        self,
        runtime: FoundationRuntime,
        split: str,
        dataset: str,
    ) -> MultiplexDataset:
        cache = runtime.options.setdefault("datasets", {})
        key = (split, dataset)
        if key in cache:
            return cache[key]
        if runtime.panel_config is None or runtime.tokenizer_config is None:
            raise ValueError(
                "ImmuVis runtime lacks panel or tokenizer configuration."
            )
        panel_config = dict(runtime.panel_config)
        panel_config["datasets"] = [dataset]
        source = MultiplexDataset(
            panels_config=panel_config,
            split=split,
            marker_tokenizer=runtime.tokenizer_config,
            transform=None,
            **runtime.data_config,
        )
        cache[key] = source
        return source

    def list_images(
        self,
        runtime: FoundationRuntime,
        split: str,
        dataset: str,
    ) -> dict[str, Path]:
        source = self._dataset(runtime, split, dataset)
        return {
            Path(image_path).stem: Path(image_path)
            for image_path, _panel in source.imgs
        }

    def load_image(
        self,
        runtime: FoundationRuntime,
        split: str,
        dataset: str,
        image_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        source = self._dataset(runtime, split, dataset)
        index = next(
            (
                position
                for position, (path, _panel) in enumerate(source.imgs)
                if Path(path).stem == Path(image_name).stem
            ),
            None,
        )
        if index is None:
            raise FileNotFoundError(f"Image not found in {split}/{dataset}: {image_name}")
        image, channel_ids, _panel, _path = source[index]
        return image, channel_ids

    def encode(
        self,
        model: torch.nn.Module,
        images: torch.Tensor,
        channel_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        output = model.encode(images, channel_ids)["output"]
        if output.ndim == 4:
            return output.mean(dim=(2, 3))
        return output
