"""Persistent cache for embeddings computed by the live frozen encoder."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .config import BenchmarkConfig
from .data import BenchmarkTask
from .foundation_models.base import FoundationRuntime


_GB = 1024**3


def _directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for filename in files:
            file_path = Path(root) / filename
            try:
                total += file_path.stat().st_size
            except OSError:
                continue
    return total


class EmbeddingCache:
    """Atomic NPZ cache with configurable warning and stop thresholds."""

    def __init__(
        self,
        settings: dict,
        logger: Callable[[str], None] = print,
    ):
        self.enabled = bool(settings.get("enabled", False))
        self.path = Path(
            settings.get(
                "path",
                "embeddings_cache",
            )
        ).expanduser()
        if not self.path.is_absolute():
            self.path = (Path.cwd() / self.path).resolve()
        self.warn_size_gb = float(settings.get("warn_size_gb", 70))
        self.stop_size_gb = float(settings.get("stop_size_gb", 150))
        self.logger = logger
        self._warned_size = False
        self._stopped = False
        self.current_size = _directory_size(self.path) if self.enabled else 0
        if self.enabled:
            self._check_warning()
            if self.current_size >= self.stop_size_gb * _GB:
                self._stopped = True
                self.logger(
                    "Embedding cache is at or above "
                    f"{self.stop_size_gb:g} GB; saving is disabled."
                )

    def _check_warning(self) -> None:
        if (
            not self._warned_size
            and self.current_size >= self.warn_size_gb * _GB
        ):
            self.logger(
                "WARNING: embedding cache is "
                f"{self.current_size / _GB:.1f} GB, above the "
                f"{self.warn_size_gb:g} GB warning threshold."
            )
            self._warned_size = True

    @staticmethod
    def _file_info(path: Path | None) -> dict[str, object]:
        if path is None:
            return {}
        info: dict[str, object] = {"path": str(path)}
        try:
            stat = path.stat()
            info.update({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
        except OSError:
            pass
        return info

    def cache_key(
        self,
        task: BenchmarkTask,
        runtime: FoundationRuntime,
    ) -> str:
        bag_manifest = sorted(
            (
                bag.sample_id,
                tuple(
                    (
                        crop.image_name,
                        crop.split,
                        crop.coords0,
                        crop.coords1,
                    )
                    for crop in bag.crops
                ),
            )
            for bag in task.bags
        )
        payload = {
            "schema_version": 3,
            "dataset": task.dataset,
            "adapter": runtime.adapter.name,
            "adapter_key": runtime.adapter.cache_key(runtime),
            "model_spec": {
                "adapter": runtime.spec.adapter,
                "checkpoint": str(runtime.spec.checkpoint or ""),
                "config": str(runtime.spec.config or ""),
                "embedding_dim": runtime.spec.embedding_dim,
                "options": runtime.spec.options,
            },
            "checkpoint": self._file_info(runtime.spec.checkpoint),
            "tokenizer_config": runtime.tokenizer_config,
            "panel_config": runtime.panel_config,
            "data_config": runtime.data_config,
            "bags": bag_manifest,
        }
        return self.key_from_payload(payload)

    @staticmethod
    def key_from_payload(payload: dict) -> str:
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.path / f"{key[:24]}.npz"

    def load(
        self,
        key: str,
        expected_sample_ids: list[str],
    ) -> tuple[torch.Tensor, ...] | None:
        if not self.enabled:
            return None
        path = self._cache_path(key)
        if not path.exists():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                embeddings = np.asarray(data["embeddings"], dtype=np.float32)
                offsets = np.asarray(data["offsets"], dtype=np.int64)
                sample_ids = [str(value) for value in data["sample_ids"].tolist()]
            if len(offsets) != len(sample_ids) + 1:
                raise ValueError("offset count does not match sample count")
            by_id = {
                sample_id: embeddings[offsets[index] : offsets[index + 1]]
                for index, sample_id in enumerate(sample_ids)
            }
            if set(by_id) != set(expected_sample_ids):
                raise ValueError("sample IDs do not match the requested task")
            bags = tuple(
                torch.from_numpy(by_id[sample_id].copy())
                for sample_id in expected_sample_ids
            )
        except Exception as error:
            self.logger(
                f"WARNING: could not load embedding cache {path}: {error}"
            )
            return None
        self.logger(f"Embedding cache hit: {path}")
        return bags

    def save(
        self,
        key: str,
        sample_ids: list[str],
        embeddings: tuple[torch.Tensor, ...],
    ) -> None:
        if not self.enabled or self._stopped:
            return
        if not embeddings:
            return

        lengths = np.asarray(
            [embedding.shape[0] for embedding in embeddings],
            dtype=np.int64,
        )
        offsets = np.concatenate(([0], np.cumsum(lengths)))
        flat = torch.cat(embeddings, dim=0).detach().cpu().numpy().astype(
            np.float32, copy=False
        )
        estimated_size = flat.nbytes + offsets.nbytes + sum(
            len(sample_id.encode("utf-8")) + 32 for sample_id in sample_ids
        )
        projected_size = self.current_size + estimated_size
        if projected_size >= self.stop_size_gb * _GB:
            self._stopped = True
            self.logger(
                "WARNING: embedding cache would reach "
                f"{projected_size / _GB:.1f} GB; refusing to save further "
                f"embeddings at the {self.stop_size_gb:g} GB limit."
            )
            return

        try:
            self.path.mkdir(parents=True, exist_ok=True)
            file_descriptor, temporary_name = tempfile.mkstemp(
                prefix=".pending-", suffix=".npz", dir=self.path
            )
            os.close(file_descriptor)
            temporary_path = Path(temporary_name)
            np.savez(
                temporary_path,
                embeddings=flat,
                offsets=offsets,
                sample_ids=np.asarray(sample_ids, dtype=np.str_),
            )
            final_path = self._cache_path(key)
            os.replace(temporary_path, final_path)
            self.current_size = _directory_size(self.path)
            self._check_warning()
            if self.current_size >= self.stop_size_gb * _GB:
                self._stopped = True
                self.logger(
                    "WARNING: embedding cache reached "
                    f"{self.current_size / _GB:.1f} GB; saving is disabled."
                )
            else:
                self.logger(
                    f"Saved embedding cache: {final_path} "
                    f"({self.current_size / _GB:.2f} GB total)"
                )
        except Exception as error:
            temporary_path = locals().get("temporary_path")
            if isinstance(temporary_path, Path) and temporary_path.exists():
                temporary_path.unlink()
            self.logger(f"WARNING: embedding cache save failed: {error}")
