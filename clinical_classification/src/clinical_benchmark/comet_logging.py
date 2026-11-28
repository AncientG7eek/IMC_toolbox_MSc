"""Optional Comet ML logging for clinical benchmark runs."""

from __future__ import annotations

import atexit
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .config import BenchmarkConfig


def redact_secrets(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return redact_secrets(asdict(value))
    if isinstance(value, dict):
        return {
            key: (
                "<redacted>"
                if _is_secret_key(key)
                else redact_secrets(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_secrets(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _is_secret_key(key: object) -> bool:
    normalized = str(key).lower()
    return (
        "api_key" in normalized
        or "password" in normalized
        or "secret" in normalized
        or normalized == "token"
        or normalized.endswith("_token")
    )


def _task_slug(dataset: str, feature: str) -> str:
    return f"{dataset}/{feature}".replace(" ", "_")


class CometTracker:
    """Small helper that keeps Comet failures separate from benchmark results."""

    def __init__(
        self,
        config: BenchmarkConfig,
        mode: str,
        output_dir: Path,
        resolved_config: dict[str, Any],
    ):
        self.enabled = bool(config.comet.get("enabled", False))
        self.experiment = None
        self._ended = False
        self._warnings: set[str] = set()
        self.required = bool(config.comet.get("required", False))
        if not self.enabled:
            return

        try:
            import comet_ml

            project_name = config.comet.get("project_name")
            if not project_name:
                raise ValueError(
                    "comet.project_name is required when Comet is enabled."
                )

            common_kwargs = {
                "project_name": str(project_name),
                "workspace": config.comet.get("workspace"),
                "api_key": config.comet.get("api_key"),
                "auto_metric_logging": False,
                "auto_param_logging": False,
                "auto_histogram_weight_logging": False,
                "auto_histogram_gradient_logging": False,
                "auto_histogram_activation_logging": False,
                "log_graph": False,
                "log_code": bool(config.comet.get("log_code", False)),
                "parse_args": False,
                "log_env_details": False,
                "log_git_metadata": False,
                "log_git_patch": False,
                "log_env_gpu": False,
                "log_env_host": False,
                "log_env_cpu": False,
                "log_env_network": False,
                "log_env_disk": False,
            }
            if bool(config.comet.get("offline", False)):
                offline_directory = Path(
                    config.comet.get(
                        "offline_directory", output_dir / "comet_offline"
                    )
                ).expanduser()
                offline_directory.mkdir(parents=True, exist_ok=True)
                self.experiment = comet_ml.OfflineExperiment(
                    offline_directory=str(offline_directory),
                    **common_kwargs,
                )
            else:
                self.experiment = comet_ml.Experiment(**common_kwargs)

            run_name = str(
                config.comet.get("run_name") or f"{output_dir.name}-{mode}"
            )
            self.experiment.set_name(run_name)
            tags = [str(tag) for tag in config.comet.get("tags", [])]
            tags.extend([mode, str(config.frozen_source)])
            self.experiment.add_tags(sorted(set(tags)))
            self.experiment.log_parameters(redact_secrets(resolved_config))
            atexit.register(self.end)
        except Exception as error:
            self.experiment = None
            if self.required:
                raise RuntimeError(
                    f"Required Comet initialization failed: {error}"
                ) from error
            print(f"Warning: Comet initialization failed: {error}", flush=True)

    def _warn_once(self, action: str, error: Exception) -> None:
        if action not in self._warnings:
            print(f"Warning: Comet {action} failed: {error}", flush=True)
            self._warnings.add(action)

    def log_fold(
        self,
        dataset: str,
        feature: str,
        fold: int,
        metrics: dict[str, Any],
        history: list[dict[str, Any]],
        *,
        log_history: bool = True,
    ) -> None:
        if self.experiment is None:
            return
        task = _task_slug(dataset, feature)
        numeric_metrics = {
            key: float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float))
        }
        try:
            self.experiment.log_metrics(
                numeric_metrics,
                step=fold,
                prefix=f"{task}/fold/",
            )
            if log_history:
                for row in history:
                    self.log_epoch(dataset, feature, fold, row)
        except Exception as error:
            self._warn_once("metric logging", error)

    def log_epoch(
        self,
        dataset: str,
        feature: str,
        fold: int,
        row: dict[str, Any],
    ) -> None:
        if self.experiment is None:
            return
        task = _task_slug(dataset, feature)
        epoch = int(row.get("epoch", 0))
        epoch_metrics = {
            key: float(value)
            for key, value in row.items()
            if key != "epoch" and isinstance(value, (int, float))
        }
        try:
            self.experiment.log_metrics(
                epoch_metrics,
                step=epoch,
                prefix=f"{task}/fold_{fold}/epoch/",
            )
        except Exception as error:
            self._warn_once("epoch metric logging", error)

    def log_task_outputs(self, directory: Path) -> None:
        if self.experiment is None:
            return
        for name in ("oof_summary.csv", "oof_predictions.csv"):
            path = directory / name
            if path.exists():
                self.log_asset(str(path))

    def log_asset(self, path: str) -> None:
        if self.experiment is not None and Path(path).exists():
            try:
                self.experiment.log_asset(path)
            except Exception as error:
                self._warn_once("asset logging", error)

    def log_frame(self, name: str, frame: pd.DataFrame) -> None:
        if self.experiment is not None and not frame.empty:
            try:
                self.experiment.log_table(name, frame)
            except Exception as error:
                self._warn_once("table logging", error)

    def end(self) -> None:
        if self.experiment is not None and not self._ended:
            try:
                self.experiment.end()
            except Exception as error:
                self._warn_once("shutdown", error)
            self._ended = True
