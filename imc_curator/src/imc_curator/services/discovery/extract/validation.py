"""Preflight validation for extraction forms."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from imc_curator.errors import CuratorUserError


def _read_toml(path: Path) -> dict:
    with path.open("rb") as file:
        return tomllib.load(file)


def _regex_error(
    form_path: Path,
    field_name: str,
    pattern: str,
    error: re.error,
) -> str:
    return (
        f"Form: {form_path}\n"
        f"Field: {field_name}\n"
        f"Pattern: {pattern!r}\n"
        f"Error: {error}"
    )


def validate_extract_regexes(examine_dir: Path) -> None:
    """Validate all marker and clinical regexes before extraction starts."""

    errors: list[str] = []

    markers_dir = examine_dir / "markers"
    for form_path in sorted(markers_dir.glob("*/*.toml")):
        parsing = _read_toml(form_path).get("marker_parsing", {})
        for field_name in (
            "biological_marker_regex",
            "metal_isotope_regex",
        ):
            pattern = str(parsing.get(field_name, "") or "")
            if not pattern:
                continue
            try:
                re.compile(pattern)
            except re.error as error:
                errors.append(
                    _regex_error(form_path, field_name, pattern, error)
                )

    clinical_dir = examine_dir / "clinical"
    for form_path in sorted(clinical_dir.rglob("*.toml")):
        matching = _read_toml(form_path).get(
            "clinical_matching",
            {},
        )
        image_pattern = str(
            matching.get("image_name_regex", "") or ""
        )
        id_pattern = str(matching.get("id_value_regex", "") or "")

        if not image_pattern:
            errors.append(
                f"Form: {form_path}\n"
                "Field: image_name_regex\n"
                "Error: this required regex is empty."
            )
        else:
            try:
                re.compile(image_pattern)
            except re.error as error:
                errors.append(
                    _regex_error(
                        form_path,
                        "image_name_regex",
                        image_pattern,
                        error,
                    )
                )

        if id_pattern:
            try:
                re.compile(id_pattern)
            except re.error as error:
                errors.append(
                    _regex_error(
                        form_path,
                        "id_value_regex",
                        id_pattern,
                        error,
                    )
                )

    if errors:
        raise CuratorUserError(
            "Extraction cannot start because one or more regular "
            "expressions are invalid.\n\n"
            + "\n\n".join(errors)
            + "\n\nFix the listed fields in the examine forms and rerun:\n"
            "  imc-curator extract <project>"
        )
