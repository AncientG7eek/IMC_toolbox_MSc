
import typer

from imc_curator.config import get_projects_dir, load_config
from imc_curator.services.curation.curate.standardize import (
    load_marker_mapping,
    load_clinical_mapping,
)
from imc_curator.services.curation.curate.input_loader import (
    load_extracted_markers,
    load_extracted_clinical,
)
from imc_curator.services.curation.curate.manifest_writer import (
    write_curation_manifests,
)
from imc_curator.completion import complete_datasets
from imc_curator.error_handling import (
    require_directory,
    require_existing_project,
)
from imc_curator.errors import CuratorUserError
from imc_curator.services.processing.project_preprocessing import (
    ensure_project_preprocessed,
)


def curate(
    name: str = typer.Argument(
        ...,
        help="Name of the cohort project to curate.",
        autocompletion=complete_datasets,
    ),
) -> None:
    """Suggest mappings and generate editable curation manifests."""
    project_dir = get_projects_dir() / name

    require_existing_project(project_dir, name)
    ensure_project_preprocessed(project_dir, load_config())

    extract_dir = project_dir / "curation_manifests" / "extract"
    marker_dir = project_dir / "metadata" / "markers" / "selected"
    clinical_dir = project_dir / "metadata" / "clinical" / "selected"

    require_directory(
        marker_dir,
        "Selected marker metadata directory",
        instruction=(
            "Run the extraction step first:\n"
            f"  imc-curator extract {name}"
        ),
    )

    marker_files = sorted(marker_dir.glob("*.csv"))
    if not marker_files:
        raise CuratorUserError(
            "No selected marker panel tables were found.\n\n"
            f"Expected CSV files in:\n  {marker_dir}\n\n"
            "Run the extraction step first:\n"
            f"  imc-curator extract {name}"
        )

    clinical_files = (
        sorted(clinical_dir.glob("*_image_clinical_matches.csv"))
        if clinical_dir.is_dir()
        else []
    )

    marker_mapping = load_marker_mapping()
    clinical_mapping = load_clinical_mapping()

    marker_inputs = load_extracted_markers(
        project_name=name,
        marker_mapping=marker_mapping,
    )

    clinical_inputs = [
        load_extracted_clinical(
            path=path,
            clinical_mapping=clinical_mapping,
        )
        for path in clinical_files
    ]

    manifest_paths = write_curation_manifests(
        project_dir=project_dir,
        marker_input=marker_inputs,
        clinical_input=clinical_inputs,
    )

    typer.echo("Curation review manifests created:")

    for category, paths in manifest_paths.items():
        if not paths:
            typer.echo(f"  {category}: none")
            continue

        for path in paths:
            typer.echo(f"  {category}: {path}")

    typer.echo(
        f"Loaded {len(marker_inputs)} marker table(s) and "
        f"{len(clinical_inputs)} clinical table(s)."
    )
