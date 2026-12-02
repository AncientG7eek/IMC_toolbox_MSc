import re
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import tomli_w

from imc_curator.errors import CuratorUserError

if TYPE_CHECKING:
    from imc_curator.progress_bar import ProgressManager


IMAGE_EXTENSIONS = {".tif", ".tiff"}


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "").strip())
    return cleaned.strip("._")


def _resolve_path(path: str, project_dir: Path) -> Path:
    """Resolve a path relative to the project unless it is absolute."""
    path = Path(path)

    if path.is_absolute():
        return path

    return project_dir / path


def _read_form(form_path: Path) -> dict:
    """Read a TOML form."""
    with form_path.open("rb") as form_file:
        return tomllib.load(form_file)


def _read_csv_table(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(
            path,
            encoding="utf-8-sig",
            sep=None,
            engine="python",
        )
    except UnicodeDecodeError:
        return pd.read_csv(
            path,
            encoding="latin-1",
            sep=None,
            engine="python",
        )


def _extract_id(value: object, pattern: str) -> str | None:
    """Extract an identifier using the first regex capture group."""
    if pd.isna(value):
        return None

    if not str(pattern).strip():
        return str(value)

    match = re.search(pattern, str(value))

    if match is None:
        return None

    if match.lastindex:
        return match.group(1)

    return match.group(0)


def extract_clinical_tables(
    project_dir: Path,
    forms_dir: Path,
    output_dir: Path,
    info_output_dir: Path,
    images_dir: Path | None = None,
    progress: "ProgressManager | None" = None,
) -> str:
    """
    Select clinical features and match clinical records to image names
    using the completed TOML forms.
    """
    project_dir = project_dir.resolve()
    forms_dir = _resolve_path(str(forms_dir), project_dir)
    output_dir = _resolve_path(str(output_dir), project_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    info_output_dir = _resolve_path(
        str(info_output_dir),
        project_dir,
    )
    info_output_dir.mkdir(parents=True, exist_ok=True)

    if images_dir is None:
        images_dir = project_dir / "data" / "raw" / "unpacked"
    else:
        images_dir = _resolve_path(str(images_dir), project_dir)

    form_paths = sorted(forms_dir.rglob("*.toml"))

    if not form_paths:
        return f"No clinical TOML forms found in:\n  {forms_dir}"

    if not images_dir.is_dir():
        return (
            "Clinical extraction skipped: populated images directory "
            f"was not found:\n  {images_dir}"
        )

    image_paths = sorted(
        (
            path
            for path in images_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: str(path).lower(),
    )

    if not image_paths:
        return f"No TIFF images found in:\n  {images_dir}"

    reports = [
        "",
        "CLINICAL EXTRACTION",
        f"Found {len(form_paths)} clinical form(s):",
        f"Images to match: {len(image_paths)}",
    ]

    form_iterable = (
        progress.track(
            form_paths,
            description="Parsing clinical forms",
            total=len(form_paths),
            item_description=lambda path: path.name,
        )
        if progress
        else form_paths
    )

    for form_path in form_iterable:
        form = _read_form(form_path)

        source_config = form.get("source", {})
        matching_config = form.get("clinical_matching", {})
        review_config = form.get("review", {})
        cohort_config = form.get("cohort", {})
        requested_name = str(cohort_config.get("name", "") or "").strip()

        source_csv = _resolve_path(
            source_config["path"],
            project_dir,
        )
        review_csv = _resolve_path(
            source_config["review_csv"],
            project_dir,
        )

        identifier_column = matching_config.get(
            "identifier_column", ""
        )
        image_name_regex = matching_config.get(
            "image_name_regex", ""
        )
        id_value_regex = matching_config.get(
            "id_value_regex", ""
        )

        if not identifier_column:
            raise ValueError(
                f"{form_path}: identifier_column is required."
            )

        if not image_name_regex:
            raise ValueError(
                f"{form_path}: image_name_regex is required."
            )

        for field_name, pattern in (
            ("image_name_regex", image_name_regex),
            ("id_value_regex", id_value_regex),
        ):
            try:
                re.compile(pattern)
            except re.error as error:
                raise CuratorUserError(
                    "Invalid clinical identifier regex.\n\n"
                    f"Form:\n  {form_path}\n"
                    f"Field: {field_name}\n"
                    f"Pattern: {pattern!r}\n"
                    f"Error: {error}"
                ) from None

        for csv_path in (source_csv, review_csv):
            if not csv_path.is_file():
                raise FileNotFoundError(
                    f"CSV specified by {form_path} was not found:\n"
                    f"  {csv_path}"
                )

        clinical_table = _read_csv_table(source_csv)
        review_table = _read_csv_table(review_csv)

        if identifier_column not in clinical_table.columns:
            raise ValueError(
                f"{form_path}: identifier column "
                f"{identifier_column!r} was not found in "
                f"{source_csv.name}. Available columns: "
                f"{list(clinical_table.columns)}"
            )

        selection_row_index = review_config.get(
            "selection_row_index"
        )

        if selection_row_index is None:
            raise ValueError(
                f"{form_path}: review.selection_row_index is required."
            )

        if not 0 <= selection_row_index < len(review_table):
            raise ValueError(
                f"{form_path}: selection_row_index "
                f"{selection_row_index} is outside the review CSV "
                f"data rows (0–{len(review_table) - 1})."
            )

        selection_row = review_table.iloc[selection_row_index]

        # Select columns marked 1 in the final review row.
        selected_columns = []

        for column in review_table.columns:
            value = pd.to_numeric(
                pd.Series([selection_row[column]]),
                errors="coerce",
            ).iloc[0]

            if pd.isna(value) or value not in (0, 1):
                raise ValueError(
                    f"{review_csv}: selection row value for "
                    f"column {column!r} must be 0 or 1."
                )

            if value == 1:
                selected_columns.append(column)

        selected_feature_columns = list(selected_columns)

        # The identifier must remain available for matching.
        if identifier_column not in selected_columns:
            selected_columns.append(identifier_column)

        # Keep the identifier as the left-most selected column.
        if identifier_column in selected_columns:
            selected_columns = [
                identifier_column
            ] + [
                column
                for column in selected_columns
                if column != identifier_column
            ]

        missing_columns = [
            column
            for column in selected_columns
            if column not in clinical_table.columns
        ]

        if missing_columns:
            raise ValueError(
                f"{form_path}: selected columns are missing from "
                f"the original clinical CSV: {missing_columns}"
            )

        selected_table = clinical_table[selected_columns].copy()

        # Extract identifiers from the complete clinical dataset.
        selected_table["_match_id"] = selected_table[
            identifier_column
        ].map(lambda value: _extract_id(value, id_value_regex))

        unmatched_clinical = selected_table["_match_id"].isna()

        # Save selected clinical data without the internal matching column.
        output_stem = _safe_name(requested_name) or form_path.stem.removesuffix(
            "_form"
        )

        selected_output = output_dir / f"{output_stem}_selected.csv"

        selected_table.drop(
            columns=["_match_id"]
        ).to_csv(selected_output, index=False)

        # Extract an identifier from each image filename.
        image_records = []

        for image_path in image_paths:
            image_id = _extract_id(
                image_path,
                image_name_regex,
            )

            image_records.append(
                {
                    "image_path": image_path.relative_to(
                        project_dir
                    ).as_posix(),
                    "image_name": image_path.name,
                    "image_id": image_id,
                }
            )

        image_table = pd.DataFrame(image_records)

        # Left join preserves images even when no clinical record matches.
        matches = image_table.merge(
            selected_table,
            left_on="image_id",
            right_on="_match_id",
            how="left",
            indicator=True,
        )

        matched_images = matches["_merge"] == "both"
        unmatched_images = matches["image_id"].isna() | ~matched_images

        matches = matches[matches["_merge"] == "both"]
        matches = matches.drop(
            columns=[
                column
                for column in ("_match_id", "_merge", identifier_column)
                if column in matches.columns
            ]
        )

        matches_output = output_dir / f"{output_stem}_image_clinical_matches.csv"
        matches.to_csv(matches_output, index=False)

        selected_features = {}
        rejected_features = {}
        for column in clinical_table.columns:
            unique_values = [
                str(value)
                for value in clinical_table[column].dropna().unique()
            ]
            if column in selected_feature_columns:
                selected_features[column] = unique_values
            else:
                rejected_features[column] = unique_values

        associated_images = [
            str(value)
            for value in matches["image_path"].dropna().unique()
        ]

        info_data = {
            "name": output_stem,
            "original_csv": source_csv.name,
            "images": associated_images,
            "selected_features": selected_features,
            "rejected_features": rejected_features,
        }
        info_path = info_output_dir / f"{output_stem}.toml"
        info_path.write_bytes(
            tomli_w.dumps(info_data).encode("utf-8")
        )

        reports.extend(
            [
                f"Form: {form_path.resolve()}",
                f"Original clinical CSV: {source_csv.resolve()}",
                f"Selected features: {len(selected_columns)} columns",
                f"Clinical rows: {len(clinical_table)}",
                f"Images matched: {matched_images.sum()}",
                f"Images unmatched: {unmatched_images.sum()}",
                f"Clinical rows without an extracted ID: "
                f"{unmatched_clinical.sum()}",
                f"Selected clinical output: {selected_output.resolve()}",
                f"Image-clinical matches: {matches_output.resolve()}",
                f"Cohort info: {info_path.resolve()}",
            ]
        )

    return "\n".join(reports)
