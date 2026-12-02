
import hashlib
import json
import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from imc_curator.config import load_search_config
from imc_curator.services.discovery.examine.submodules.panel_review_form import (
    create_panel_review,
)
from imc_curator.services.discovery.examine.submodules.panel_assignment import (
    append_assignments,
    load_assignments,
    prune_assignments,
)


REVIEW_COLUMN = "KEEP/REJECT [0/1]"
MAX_EXAMPLE_IMAGES = 6
IMAGE_EXTENSIONS = {".tif", ".tiff"}


@dataclass(frozen=True)
class MarkerPanelGroup:
    """Marker tables with identical normalized content."""

    panel_id: str
    panel_table: pd.DataFrame
    source_files: tuple[Path, ...]


def toml_string(value: str) -> str:
    """Encode a string as a valid TOML basic string."""
    return json.dumps(str(value), ensure_ascii=False)



def path_for_form(path: Path, project_dir: Path) -> str:
    """Prefer project-relative paths in generated forms."""
    path = path.resolve()
    project_dir = project_dir.resolve()

    try:
        return path.relative_to(project_dir).as_posix()
    except ValueError:
        # The file is outside the project directory.
        return str(path)


def _normalized_cell(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def _table_payload(table: pd.DataFrame) -> str:
    """Serialize a panel table without CSV formatting differences."""
    payload = {
        "columns": [str(column) for column in table.columns],
        "rows": [
            [_normalized_cell(value) for value in row]
            for row in table.itertuples(index=False, name=None)
        ],
    }
    return json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _panel_id_for_table(table: pd.DataFrame) -> str:
    digest = hashlib.sha1(
        _table_payload(table).encode("utf-8")
    ).hexdigest()[:10]
    return f"panel_{digest}"


def _read_marker_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".xlsx":
        return pd.read_excel(path, engine="openpyxl")
    return pd.read_csv(path)


def _group_marker_tables(
    marker_files: list[Path],
) -> tuple[list[MarkerPanelGroup], dict[Path, MarkerPanelGroup]]:
    """Group byte-independent but content-identical marker tables."""
    groups: dict[str, MarkerPanelGroup] = {}
    group_by_file: dict[Path, MarkerPanelGroup] = {}

    for marker_file in marker_files:
        table = _read_marker_table(marker_file)
        panel_id = _panel_id_for_table(table)
        existing = groups.get(panel_id)
        if existing is None:
            existing = MarkerPanelGroup(
                panel_id=panel_id,
                panel_table=table,
                source_files=(),
            )
            groups[panel_id] = existing
        groups[panel_id] = MarkerPanelGroup(
            panel_id=panel_id,
            panel_table=existing.panel_table,
            source_files=(*existing.source_files, marker_file),
        )
        group_by_file[marker_file] = groups[panel_id]

    return list(groups.values()), group_by_file


def _untouched_generated_csv_form(
    *,
    form_path: Path,
    review_path: Path,
    project_dir: Path,
) -> bool:
    """Return whether a generated form and review retain their original state."""
    if not form_path.is_file() or not review_path.is_file():
        return False

    try:
        with form_path.open("rb") as form_file:
            form = tomllib.load(form_file)
    except (OSError, tomllib.TOMLDecodeError):
        return False

    panel_name = str(form.get("panel", {}).get("name", "") or "").strip()
    parsing = form.get("marker_parsing", {})
    parsing_values = [
        str(value or "").strip()
        for value in parsing.values()
    ]
    if panel_name or any(parsing_values):
        return False

    source = form.get("source", {})
    source_path = Path(str(source.get("path", "")))
    if not source_path.is_absolute():
        source_path = project_dir / source_path
    if not source_path.is_file():
        return False

    try:
        source_table = _read_marker_table(source_path)
        source_table[REVIEW_COLUMN] = 1
        source_payload = _table_payload(source_table)
        review_payload = _table_payload(pd.read_csv(review_path))
    except (OSError, ValueError, pd.errors.ParserError):
        return False

    return source_payload == review_payload


def _remove_superseded_csv_forms(
    *,
    markers_output_dir: Path,
    project_dir: Path,
    groups: list[MarkerPanelGroup],
) -> set[str]:
    """Remove untouched forms generated before CSV panel deduplication."""
    removed_assignment_keys: set[str] = set()

    for group in groups:
        if len(group.source_files) < 2:
            continue
        for source_file in group.source_files:
            stem = source_file.stem
            if stem == group.panel_id:
                continue
            form_dir = markers_output_dir / stem
            form_path = form_dir / f"markers_form_{stem}.toml"
            review_path = form_dir / f"markers_review_{stem}.csv"
            if not form_dir.exists():
                removed_assignment_keys.add(f"{stem}.csv")
                continue
            if not _untouched_generated_csv_form(
                form_path=form_path,
                review_path=review_path,
                project_dir=project_dir,
            ):
                continue

            expected_files = {
                form_path.resolve(),
                review_path.resolve(),
            }
            existing_files = {
                path.resolve()
                for path in form_dir.rglob("*")
                if path.is_file()
            }
            if not existing_files.issubset(expected_files):
                continue

            shutil.rmtree(form_dir)
            removed_assignment_keys.add(f"{stem}.csv")

    return removed_assignment_keys


def _active_form_assignment_keys(markers_output_dir: Path) -> set[str]:
    """Return assignment keys backed by an existing generated panel form."""
    return {
        f"{form_path.parent.name}.csv"
        for form_path in markers_output_dir.glob(
            "*/markers_form_*.toml"
        )
    }



def markers_csv_parser(
    markers_file_path: Path,
    review_csv_path: Path,
    project_dir: Path,
    marker_table: pd.DataFrame | None = None,
) -> str:
    """Create an editable marker review CSV and its TOML instructions."""
    if marker_table is None:
        if markers_file_path.suffix.lower() == ".xlsx":
            marker_table = pd.read_excel(
                markers_file_path,
                engine="openpyxl",
            )
        else:
            marker_table = pd.read_csv(markers_file_path)

    marker_table[REVIEW_COLUMN] = 1

    review_csv_path.parent.mkdir(parents=True, exist_ok=True)
    marker_table.to_csv(review_csv_path, index=False)

    source_path = path_for_form(markers_file_path, project_dir)
    review_path = path_for_form(review_csv_path, project_dir)

    return f'''# IMC CURATION — MARKER PANEL FORM
#
# PURPOSE
# This form helps configure automatic parsing of a marker-panel table
# from the IMC repository currently being curated.
#
# Read these instructions before filling in the answers.
#
# STEP 1 — REVIEW THE LINKED CSV
# Open the review CSV specified below:
#
#     {review_path}
#
# The CSV contains the original marker-panel table and an additional
# column named "KEEP/REJECT [0/1]".
#
# Fill this column for each marker:
#   1 = keep this marker
#   0 = reject this marker
#
# Do not rename the review column. Keep the original table columns intact.
# Save the CSV after editing it.
#
# In the bottom part of this document named [marker_parsing]:
#
# STEP 2 — IDENTIFY THE MARKER COLUMN (REQUIRED)
# Enter the exact column name that contains the biological marker names.
# Copy the column name exactly as it appears in the CSV header.
#
# STEP 3 — OPTIONAL MARKER-NAME CLEANING
# If marker values contain extra text that must be removed, enter a regex
# pattern that extracts the desired marker name.
#
# STEP 4 — IDENTIFY OPTIONAL COLUMNS
# If the table has a column containing channel numbers, enter its exact
# column name. Otherwise, leave the answer as an empty string.
#
# If the table has a column containing metal isotopes, enter its exact
# column name. Otherwise, leave the answer as an empty string.
#
# STEP 5 — OPTIONAL METAL-NAME CLEANING
# If metal values contain extra text that must be removed, enter a regex
# pattern that extracts the desired marker name.
#
# Leave the regex empty if no cleaning is needed.
# The regex will be used by the parsing script; it is not applied here.
#
# IMPORTANT
#   - Keep this file in TOML format.
#   - Do not remove or rename the keys below.
#   - Answers must be TOML strings, including the quotation marks.
#   - Leave optional answers as '' if they are not applicable.
#   - The next parsing step will read this form and the linked review CSV.

[source]
# Original marker-panel table supplied in the populated project.
path = {toml_string(source_path)}

# Editable review CSV. This is where you mark markers as keep/reject.
review_csv = {toml_string(review_path)}

[marker_parsing]
# REQUIRED: exact column name containing biological marker names.
biological_marker_column = ''

# OPTIONAL: regex used to extract/clean the biological marker name.
biological_marker_regex = ''

# OPTIONAL: exact column name containing channel numbers.
channel_number_column = ''

# OPTIONAL: exact column name containing metal isotope names.
metal_isotope_column = ''

# OPTIONAL: regex used to extract/clean the metal isotope name.
metal_isotope_regex = ''
'''


def selected_panel_csv_parser(
    markers_file_path: Path,
    review_csv_path: Path,
    project_dir: Path,
) -> str:
    """Create a review form for an OME/MCD selected-panel CSV."""
    marker_table = pd.read_csv(markers_file_path)
    marker_table[REVIEW_COLUMN] = 1

    review_csv_path.parent.mkdir(parents=True, exist_ok=True)
    marker_table.to_csv(review_csv_path, index=False)

    source_path = path_for_form(markers_file_path, project_dir)
    review_path = path_for_form(review_csv_path, project_dir)

    return f'''# IMC CURATION — SELECTED PANEL REVIEW FORM
#
# PURPOSE
# Review the channels in an extracted OME/MCD panel.
#
# The linked CSV already contains the canonical columns:
#   biological_marker, channel_number, metal_isotope
#
# Fill KEEP/REJECT [0/1]:
#   1 = keep this channel
#   0 = reject this channel
#
# The optional regexes below clean the parsed values before the panel is
# finalized.

[source]
path = {toml_string(source_path)}
review_csv = {toml_string(review_path)}

[marker_parsing]
# OPTIONAL: regex used to extract/clean the biological marker name.
biological_marker_regex = ''

# OPTIONAL: regex used to extract/clean the metal isotope name.
metal_isotope_regex = ''
'''


def clinical_csv_parser(
    clinical_file_path: Path,
    review_csv_path: Path,
    project_dir: Path,
    clinical_table: pd.DataFrame | None = None,
) -> str:
    """
    Create an editable clinical review CSV and its TOML instructions.

    The review CSV contains up to six example rows and a final selection
    row initialized to 1.
    """
    if clinical_table is None:
        if clinical_file_path.suffix.lower() == ".xlsx":
            raw_table = pd.read_excel(
                clinical_file_path,
                engine="openpyxl",
            )
        else:
            raw_table = pd.read_csv(clinical_file_path)
    else:
        raw_table = clinical_table

    clinical_table = raw_table.head(6).copy()

    # Add the feature-selection row.
    selection_row = pd.DataFrame(
        [[1] * len(clinical_table.columns)],
        columns=clinical_table.columns,
    )
    clinical_review = pd.concat(
        [clinical_table, selection_row],
        ignore_index=True,
    )

    # Zero-based index of the selection row.
    selection_row_index = len(clinical_table)
    review_csv_path.parent.mkdir(parents=True, exist_ok=True)
    clinical_review.to_csv(review_csv_path, index=False)

    source_path = path_for_form(clinical_file_path, project_dir)
    review_path = path_for_form(review_csv_path, project_dir)

    return f'''# IMC CURATION — CLINICAL FEATURE FORM
#
# PURPOSE
# This form configures how clinical information is selected and matched
# to the corresponding IMC images in the project being curated.
#
# STEP 1 — REVIEW THE LINKED CLINICAL CSV
# Open the review CSV specified below:
#
#     {review_path}
#
# The CSV contains up to six example rows from the original clinical table,
# followed by a final row initialized to 1.
#
# In the final row:
#   1 = keep this column AS A CLINICAL FEATURE
#   0 = do not keep this column AS A CLINICAL FEATURE
#
# Replace 1 with 0 for every column that is not a clinical feature or that
# you do not want to retain. Leave 1 for features you want to keep.
#
# Do not remove the final selection row or rename the table columns.
# Save the CSV after editing it.
#
# In the bottom part of this document named [clinical_matching]:
#
# STEP 2 — IDENTIFY THE CLINICAL ID COLUMN (REQUIRED)
# Enter the exact column name that contains the identifier used to connect
# a clinical-table row to an image. This may identify a patient, image,
# ROI, or another entity shared between the clinical data and image names.
#
# STEP 3 — DEFINE THE IMAGE-NAME REGEX (REQUIRED)
# Enter a regex that extracts the identifier from an image filename or path.
#
# STEP 4 — DEFINE THE CLINICAL-ID REGEX (REQUIRED)
# Enter a regex that extracts the corresponding identifier from values in
# the clinical ID column selected above.
#
# The parsing script will apply the two regexes and compare their extracted
# values for equality. The patterns must therefore return comparable IDs.
#
# IMPORTANT
#   - Keep this file in TOML format.
#   - Do not remove or rename the keys below.
#   - Answers must be TOML strings, including the quotation marks.
#   - The review CSV and this TOML form are both required for parsing.
#   - The image paths below are examples to help you design the regexes.

[source]
# Original clinical table supplied in the populated project.
path = {toml_string(source_path)}

# Editable review CSV containing sample rows and the feature-selection row.
review_csv = {toml_string(review_path)}

[cohort]
name = ''

[clinical_matching]
# REQUIRED: exact column name containing the clinical identifiers.
identifier_column = ''

# REQUIRED: regex that extracts an identifier from an image filename/path.
image_name_regex = ''

# REQUIRED: regex that extracts the corresponding identifier from a
# value in the selected clinical identifier column.
id_value_regex = ''

[review]
# Zero-based row index of the final 1/0 feature-selection row in review_csv.
selection_row_index = {selection_row_index}

[examples]
# Example image paths from the populated images directory.
'''


def create_form(text: str, output_path: Path) -> Path:
    """Write TOML form text to disk and return the output path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    return output_path



def examine_marker_and_clinical_tables(
        project_dir: Path, 
        output_dir: Path,) -> str:
    """
    Discover populated marker and clinical CSVs and generate review forms.

    Forms and review CSVs are saved in separate marker and clinical folders.
    The populate manifest is not read.
    """
    project_dir = project_dir.resolve()
    search_config = load_search_config()
    categories = search_config["categories"]

    def destination_path(category: str) -> Path:
        destination = Path(categories[category]["destination"])
        if destination.is_absolute():
            return destination
        return project_dir / destination

    images_path = destination_path("images")
    markers_path = destination_path("marker_metadata")
    clinical_path = destination_path("clinical_data")
    output_dir = output_dir
    markers_output_dir = output_dir / "markers"
    clinical_output_dir = output_dir / "clinical"

    markers_output_dir.mkdir(parents=True, exist_ok=True)
    clinical_output_dir.mkdir(parents=True, exist_ok=True)

    image_to_panel_assign_path = markers_output_dir / f"assign_images_to_panels.toml"

    # Find up to six image examples for clinical matching.
    if images_path.is_dir():
        image_paths = sorted(
            (
                path
                for path in images_path.rglob("*")
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            ),
            key=lambda path: str(path).lower(),
        )
    else:
        image_paths = []

    marker_table_forms: list[tuple[Path, Path]] = []
    clinical_table_forms: list[tuple[Path, Path]] = []
    unreadable_clinical_files: list[str] = []

    # Generate marker forms.
    marker_files = (
        sorted(
            (
                path
                for path in markers_path.rglob("*")
                if path.is_file()
                and path.suffix.lower() in {".csv", ".xlsx"}
            ),
            key=lambda path: str(path).lower(),
        )
        if markers_path.is_dir()
        else []
    )

    if marker_files:
        marker_groups, group_by_file = _group_marker_tables(marker_files)
        removed_assignment_keys = _remove_superseded_csv_forms(
            markers_output_dir=markers_output_dir,
            project_dir=project_dir,
            groups=marker_groups,
        )
        existing_assignments = load_assignments(
            image_to_panel_assign_path
        )
        current_assignment_keys = {
            f"{group.panel_id}.csv"
            for group in marker_groups
        }
        valid_assignment_keys = (
            _active_form_assignment_keys(markers_output_dir)
            | current_assignment_keys
        )
        orphaned_assignment_keys = (
            set(existing_assignments) - valid_assignment_keys
        )
        assignment_keys_to_prune = (
            removed_assignment_keys | orphaned_assignment_keys
        )
        if assignment_keys_to_prune:
            prune_assignments(
                image_to_panel_assign_path,
                assignment_keys_to_prune,
            )

        existing_assignments = load_assignments(image_to_panel_assign_path)
        assigned_image_paths = {
            image_path
            for assigned_images in existing_assignments.values()
            for image_path in assigned_images
        }

        csv_assignments = {
            f"{group.panel_id}.csv": []
            for group in marker_groups
        }
        if marker_files:
            first_csv_marker = marker_files[0]

            for image_path in image_paths:
                relative_image_path = path_for_form(
                    image_path,
                    project_dir,
                )
                if relative_image_path in assigned_image_paths:
                    continue

                image_prefix = image_path.name.split("_")[0].casefold()
                matching_marker = next(
                    (
                        marker_file
                        for marker_file in marker_files
                        if marker_file.name.split("_")[0].casefold()
                        == image_prefix
                    ),
                    first_csv_marker,
                )
                group = group_by_file[matching_marker]
                csv_assignments[f"{group.panel_id}.csv"].append(
                    relative_image_path
                )

        append_assignments(image_to_panel_assign_path, csv_assignments)

        for group in marker_groups:
            source_paths = [
                path_for_form(path, project_dir)
                for path in group.source_files
            ]
            _, form_path = create_panel_review(
                panel_id=group.panel_id,
                panel_table=group.panel_table,
                source_path=source_paths[0],
                source_paths=source_paths,
                markers_output_dir=markers_output_dir,
                project_dir=project_dir,
                parsed_columns=False,
            )
            marker_table_forms.append(
                (group.source_files[0].resolve(), form_path)
            )

    # Generate clinical forms.
    if clinical_path.is_dir():
        clinical_files = sorted(
            (
                path
                for path in clinical_path.rglob("*")
                if path.is_file()
                and path.suffix.lower() in {".csv", ".xlsx"}
            ),
            key=lambda path: str(path).lower(),
        )

        for clinical_file in clinical_files:
            stem = clinical_file.stem

            review_csv_path = (
                clinical_output_dir / stem / f"clinical_review_{stem}.csv"
            )
            form_path = clinical_output_dir / stem / f"clinical_form_{stem}.toml"

            try:
                if clinical_file.suffix.lower() == ".xlsx":
                    clinical_table = pd.read_excel(
                        clinical_file,
                        engine="openpyxl",
                    )
                    form_text = clinical_csv_parser(
                        clinical_file_path=clinical_file,
                        review_csv_path=review_csv_path,
                        project_dir=project_dir,
                        clinical_table=clinical_table,
                    )
                else:
                    form_text = clinical_csv_parser(
                        clinical_file_path=clinical_file,
                        review_csv_path=review_csv_path,
                        project_dir=project_dir,
                    )
            except Exception:
                unreadable_clinical_files.append(str(clinical_file))
                continue
            form_path = create_form(form_text, form_path).resolve()
            clinical_table_forms.append((clinical_file.resolve(), form_path))

    # Build the terminal report.
    report_lines = [
        "",
        "Marker and clinical tables examination complete",
        "=" * 47,
        "",
        f"Found {len(marker_table_forms)} marker panel table(s):",
    ]

    if marker_table_forms:
        report_lines.extend(
            f"  {source_path}"
            for source_path, _ in marker_table_forms
        )
        report_lines.append(
            "Please fill the following forms to parse them automatically:"
        )

        report_lines.append(f"  Image assignment:       {image_to_panel_assign_path}")
        report_lines.append("")
        report_lines.append("  Channel choice:")
        report_lines.extend(
            f"  {form_path}"
            for _, form_path in marker_table_forms
        )
    else:
        report_lines.append("  No marker panel tables found.")

    report_lines.extend([
        "",
        f"Found {len(clinical_table_forms)} clinical feature table(s):",
    ])

    if clinical_table_forms:
        report_lines.extend(
            f"  {source_path}"
            for source_path, _ in clinical_table_forms
        )
        report_lines.append(
            "Please fill the following forms to parse them automatically:"
        )
        report_lines.extend(
            f"  {form_path}"
            for _, form_path in clinical_table_forms
        )
    else:
        report_lines.append("  No clinical feature tables found.")

    if unreadable_clinical_files:
        report_lines.extend(
            [
                "",
                "These xlsx files couldn't be read, please provide CSV "
                "versions of them:",
            ]
        )
        report_lines.extend(
            f"  {path}" for path in unreadable_clinical_files
        )

    return "\n".join(report_lines)
