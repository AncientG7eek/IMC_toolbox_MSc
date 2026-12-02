"""Per-project preprocessing and transformation provenance."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import tomllib

import pandas as pd
import tifffile
import tomli_w

from imc_curator.config import (
    get_processed_images_dir,
    get_selected_images_dir,
    get_unpacked_images_dir,
)
from imc_curator.errors import CuratorUserError
from imc_curator.services.processing.preprocess import (
    PreprocessConfig,
    load_preprocess_config,
    preprocess_config_path,
    preprocess_signature,
    write_default_preprocess_config,
)
from imc_curator.services.processing.preprocessing import apply_preprocessing


PROJECT_PREPROCESS_MANIFEST = Path(
    "curation_manifests/extract/preprocessing.toml"
)


@dataclass(frozen=True)
class ProjectPreprocessResult:
    """Summary of preprocessing one project."""

    processed: int
    skipped: int
    failed: int
    output_dir: Path
    manifest_path: Path
    report: str


def project_preprocess_manifest_path(project_dir: Path) -> Path:
    return project_dir / PROJECT_PREPROCESS_MANIFEST


def _project_relative(project_dir: Path, path: Path) -> str:
    return path.relative_to(project_dir).as_posix()


def _read_toml(path: Path) -> dict:
    with path.open("rb") as file:
        return tomllib.load(file)


def _load_panel_markers(
    project_dir: Path,
    panel_file: str,
) -> tuple[str, list[str]]:
    panel_path = project_dir / panel_file
    if not panel_path.is_file():
        raise CuratorUserError(
            "Selected marker panel file does not exist.\n\n"
            f"Expected file:\n  {panel_path}"
        )

    table = pd.read_csv(panel_path)
    marker_column = "biological_marker"
    channel_column = "channel_number"
    if marker_column not in table.columns:
        raise CuratorUserError(
            f"Selected marker panel has no {marker_column!r} column:\n"
            f"  {panel_path}"
        )
    table = table.sort_values(
        channel_column if channel_column in table.columns else marker_column,
        kind="stable",
    )
    markers = [
        str(value).strip()
        for value in table[marker_column].dropna()
        if str(value).strip()
    ]

    stem = panel_path.stem
    info_path = (
        project_dir
        / "curation_manifests"
        / "extract"
        / "markers"
        / f"{stem}.toml"
    )
    panel_name = stem
    if info_path.is_file():
        info = _read_toml(info_path)
        panel_name = str(info.get("name", "") or stem)
    return panel_name, markers


def _raw_image_path(
    project_dir: Path,
    selected_images_dir: Path,
    processed_images_dir: Path,
    unpacked_images_dir: Path,
    tiff_file: str,
) -> Path:
    path = Path(tiff_file)
    if path.is_absolute():
        path = path.relative_to(project_dir)

    selected_rel = selected_images_dir.relative_to(project_dir)
    processed_rel = processed_images_dir.relative_to(project_dir)
    unpacked_rel = unpacked_images_dir.relative_to(project_dir)
    if path.is_relative_to(processed_rel):
        relative = path.relative_to(processed_rel)
        return selected_images_dir / relative
    if path.is_relative_to(selected_rel):
        return project_dir / path
    if path.is_relative_to(unpacked_rel):
        relative = path.relative_to(unpacked_rel)
        return selected_images_dir / relative
    return project_dir / path


def _panel_map_rows(project_dir: Path) -> tuple[Path, list[dict[str, str]]]:
    path = (
        project_dir
        / "curation_manifests"
        / "extract"
        / "image_panel_map.csv"
    )
    if not path.is_file():
        raise CuratorUserError(
            "Image-panel map does not exist.\n\n"
            f"Expected file:\n  {path}\n\n"
            "Run extraction first."
        )
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return path, list(csv.DictReader(file))


def _write_panel_map(
    path: Path,
    rows: list[dict[str, str]],
) -> None:
    fieldnames = list(rows[0].keys()) if rows else [
        "tiff_file",
        "panel_id",
        "panel_signature",
        "panel_file",
    ]
    temporary = path.with_name(f"{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_manifest(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    try:
        temporary.write_bytes(tomli_w.dumps(data).encode("utf-8"))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _resolve_preprocess_config(
    config: dict,
    config_file: Path | None,
) -> tuple[PreprocessConfig, Path]:
    path = preprocess_config_path(config, config_file)
    if not path.is_file():
        write_default_preprocess_config(path)
    return load_preprocess_config(path), path


def preprocess_project_images(
    project_dir: Path,
    config: dict,
    *,
    config_file: Path | None = None,
    force: bool = False,
    progress=None,
) -> ProjectPreprocessResult:
    """Apply the global preprocessing profile to one project's images."""

    project_dir = project_dir.expanduser().resolve()
    selected_images_dir = get_selected_images_dir(
        project_dir,
        config,
    ).resolve()
    processed_images_dir = get_processed_images_dir(
        project_dir,
        config,
    ).resolve()
    unpacked_images_dir = get_unpacked_images_dir(
        project_dir,
        config,
    ).resolve()
    if not selected_images_dir.is_dir():
        raise CuratorUserError(
            "Raw selected images do not exist.\n\n"
            f"Expected directory:\n  {selected_images_dir}\n\n"
            "Run extraction first."
        )

    preprocess_config, config_path = _resolve_preprocess_config(
        config,
        config_file,
    )
    panel_map_path, panel_map_rows = _panel_map_rows(project_dir)
    if not panel_map_rows:
        raise CuratorUserError(
            "Image-panel map contains no images.\n\n"
            f"File:\n  {panel_map_path}"
        )

    processed_images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = project_preprocess_manifest_path(project_dir)
    previous_manifest = (
        _read_toml(manifest_path)
        if manifest_path.is_file()
        else {}
    )
    previous_signatures = {
        str(item.get("output", "")): str(item.get("signature", ""))
        for item in previous_manifest.get("images", [])
        if isinstance(item, dict)
    }

    processed_count = 0
    skipped_count = 0
    failed_count = 0
    diagnostics: list[str] = []
    image_records: list[dict] = []
    panel_cache: dict[str, tuple[str, list[str]]] = {}

    iterable = (
        progress.track(
            panel_map_rows,
            description="Preprocessing project images",
            total=len(panel_map_rows),
            item_description=lambda row: row.get("tiff_file", ""),
        )
        if progress
        else panel_map_rows
    )

    for row in iterable:
        panel_file = str(row.get("panel_file", "")).strip()
        tiff_file = str(row.get("tiff_file", "")).strip()
        if not panel_file or not tiff_file:
            failed_count += 1
            diagnostics.append(f"Incomplete image-panel row: {row}")
            continue

        source_path = _raw_image_path(
            project_dir,
            selected_images_dir,
            processed_images_dir,
            unpacked_images_dir,
            tiff_file,
        )
        if not source_path.is_file():
            failed_count += 1
            diagnostics.append(f"Source image not found: {source_path}")
            continue

        panel_result = panel_cache.get(panel_file)
        if panel_result is None:
            panel_result = _load_panel_markers(project_dir, panel_file)
            panel_cache[panel_file] = panel_result
        panel_name, markers = panel_result
        signature = preprocess_signature(
            preprocess_config,
            panel_name,
        )

        relative = source_path.relative_to(selected_images_dir)
        output_path = processed_images_dir / relative
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_relative = _project_relative(project_dir, output_path)

        existing_is_current = (
            output_path.is_file()
            and previous_signatures.get(output_relative) == signature
        )
        if existing_is_current and not force:
            with tifffile.TiffFile(output_path) as tiff:
                output_shape = (
                    list(tiff.series[0].shape)
                    if tiff.series
                    else []
                )
            skipped_count += 1
            image_records.append(
                {
                    "source": _project_relative(project_dir, source_path),
                    "output": output_relative,
                    "panel_name": panel_name,
                    "shape": output_shape,
                    "signature": signature,
                    "status": "existing",
                }
            )
            row["tiff_file"] = output_relative
            continue

        try:
            image = tifffile.imread(source_path)
            processed = apply_preprocessing(
                image,
                preprocess_config.for_dataset(panel_name),
            )
            if processed.ndim != 3:
                raise ValueError(
                    "Preprocessing produced a non-CYX image with shape "
                    f"{processed.shape}."
                )
            channel_names = (
                markers
                if markers and len(markers) == processed.shape[0]
                else []
            )
            compression = (
                None
                if preprocess_config.output.compression == "none"
                else preprocess_config.output.compression
            )
            temporary = output_path.with_name(
                f"{output_path.name}.tmp"
            )
            try:
                tifffile.imwrite(
                    temporary,
                    processed,
                    metadata={
                        "axes": "CYX",
                        "channel_names": channel_names,
                        "preprocessing": signature,
                        "source_image": _project_relative(
                            project_dir,
                            source_path,
                        ),
                    },
                    photometric="minisblack",
                    planarconfig="separate",
                    compression=compression,
                )
                temporary.replace(output_path)
            finally:
                temporary.unlink(missing_ok=True)
        except Exception as error:
            failed_count += 1
            diagnostics.append(f"{source_path}: {error}")
            continue

        processed_count += 1
        row["tiff_file"] = output_relative
        image_records.append(
            {
                "source": _project_relative(project_dir, source_path),
                "output": output_relative,
                "panel_name": panel_name,
                "shape": list(processed.shape),
                "signature": signature,
                "status": "processed",
            }
        )

    complete = failed_count == 0 and len(image_records) == len(
        panel_map_rows
    )
    manifest_data = {
        "complete": complete,
        "applied": any(
            item["signature"] != "none" for item in image_records
        ),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_source": str(config_path),
        "global_signature": preprocess_signature(preprocess_config),
        "output_dir": _project_relative(
            project_dir,
            processed_images_dir,
        ),
        "images": image_records,
        "diagnostics": diagnostics,
    }
    _write_manifest(manifest_path, manifest_data)

    if complete:
        _write_panel_map(panel_map_path, panel_map_rows)

    report_lines = [
        "",
        "PROJECT PREPROCESSING",
        f"Config: {config_path}",
        f"Output directory: {processed_images_dir}",
        f"Manifest: {manifest_path}",
        f"Processed: {processed_count}",
        f"Skipped (current): {skipped_count}",
        f"Failed: {failed_count}",
    ]
    report_lines.extend(f"  - {message}" for message in diagnostics)
    report = "\n".join(report_lines)

    if not complete:
        raise CuratorUserError(
            "Project preprocessing did not complete successfully.\n\n"
            + report
        )

    return ProjectPreprocessResult(
        processed=processed_count,
        skipped=skipped_count,
        failed=failed_count,
        output_dir=processed_images_dir,
        manifest_path=manifest_path,
        report=report,
    )


def ensure_project_preprocessed(
    project_dir: Path,
    config: dict,
) -> dict:
    """Require a complete, current preprocessing manifest for a project."""

    manifest_path = project_preprocess_manifest_path(project_dir)
    if not manifest_path.is_file():
        raise CuratorUserError(
            "Project images have not been preprocessed.\n\n"
            f"Project:\n  {project_dir.name}\n\n"
            "Run:\n"
            f"  imc-curator preprocess {project_dir.name}"
        )

    manifest = _read_toml(manifest_path)
    if not bool(manifest.get("complete", False)):
        raise CuratorUserError(
            "The project preprocessing manifest is incomplete.\n\n"
            f"Manifest:\n  {manifest_path}\n\n"
            "Rerun:\n"
            f"  imc-curator preprocess {project_dir.name} --force"
        )

    preprocess_config, config_path = _resolve_preprocess_config(
        config,
        None,
    )
    images = manifest.get("images", [])
    if not images:
        raise CuratorUserError(
            "The project preprocessing manifest contains no images.\n\n"
            f"Manifest:\n  {manifest_path}"
        )

    for item in images:
        output_path = project_dir / str(item.get("output", ""))
        if not output_path.is_file():
            raise CuratorUserError(
                "A preprocessed project image is missing.\n\n"
                f"Image:\n  {output_path}\n\n"
                "Rerun:\n"
                f"  imc-curator preprocess {project_dir.name} --force"
            )
        expected = preprocess_signature(
            preprocess_config,
            str(item.get("panel_name", "")),
        )
        actual = str(item.get("signature", ""))
        if actual != expected:
            raise CuratorUserError(
                "Project preprocessing does not match the current "
                "curated-database configuration.\n\n"
                f"Project: {project_dir.name}\n"
                f"Image: {item.get('output', '')}\n"
                f"Recorded signature: {actual!r}\n"
                f"Current signature:  {expected!r}\n"
                f"Config: {config_path}\n\n"
                "Rerun:\n"
                f"  imc-curator preprocess {project_dir.name} --force"
            )

    return manifest
