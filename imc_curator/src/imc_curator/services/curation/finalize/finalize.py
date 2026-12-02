import shutil
import typer
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

from imc_curator.config import (
    get_curated_file_path,
    get_curated_subdir,
    get_projects_dir,
    get_processed_images_dir,
    get_raw_source_dir,
    load_config,
)
from imc_curator.services.curation.finalize.clinical_globals import (
    add_paths_to_image_clinical,
    update_global_clinical_values,
    update_global_image_clinical,
)
from imc_curator.services.curation.finalize.common import (
    CLINICAL_MANIFEST_SUFFIX,
    MARKER_MANIFEST_SUFFIX,
    check_approval,
    discover_manifests,
    read_csv,
)
from imc_curator.services.curation.finalize.image_registry import (
    update_global_image_register,
)
from imc_curator.services.curation.finalize.image_split import (
    update_global_image_split,
)
from imc_curator.services.curation.finalize.mapping import (
    _validate_final_mappings,
)
from imc_curator.services.curation.finalize.marker_globals import (
    update_global_marker_channels,
    update_global_marker_names,
)
from imc_curator.error_handling import require_existing_project
from imc_curator.errors import CuratorUserError
from imc_curator.services.processing.project_preprocessing import (
    ensure_project_preprocessed,
    project_preprocess_manifest_path,
)

if TYPE_CHECKING:
    from imc_curator.progress_bar import ProgressManager


def _validate_project_name_conflicts(
    config: dict,
    project_name: str,
    cohort_names: set[str],
    panel_names: set[str],
) -> None:
    """Reject names owned by another project before changing the database."""
    register_path = get_curated_file_path(
        config,
        "global_image_register_file",
    )
    register_rows = (
        read_csv(register_path)[1]
        if register_path.is_file()
        else []
    )
    owned_cohorts = {
        row.get("cohort_name", "").strip()
        for row in register_rows
        if row.get("project_name", "").strip() == project_name
    }
    owned_panels = {
        row.get("panel_name", "").strip()
        for row in register_rows
        if row.get("project_name", "").strip() == project_name
    }

    clinical_values_path = get_curated_file_path(
        config,
        "global_clinical_values_file",
    )
    existing_cohorts = set()
    if clinical_values_path.is_file():
        existing_cohorts = {
            row.get("Cohort", "").strip()
            for row in read_csv(clinical_values_path)[1]
            if row.get("Cohort", "").strip()
        }

    marker_channels_path = get_curated_file_path(
        config,
        "global_marker_channels_file",
    )
    existing_panels = set()
    if marker_channels_path.is_file():
        marker_headers = read_csv(marker_channels_path)[0]
        existing_panels = {
            header
            for header in marker_headers
            if header != "Marker Name" and header.strip()
        }

    conflicting_cohorts = sorted(
        name
        for name in cohort_names
        if name in existing_cohorts and name not in owned_cohorts
    )
    conflicting_panels = sorted(
        name
        for name in panel_names
        if name in existing_panels and name not in owned_panels
    )
    messages = []
    if conflicting_cohorts:
        messages.append(
            "Clinical cohort names already owned by another project:\n"
            + "\n".join(f"  - {name}" for name in conflicting_cohorts)
        )
    if conflicting_panels:
        messages.append(
            "Panel names already owned by another project:\n"
            + "\n".join(f"  - {name}" for name in conflicting_panels)
        )
    if messages:
        raise CuratorUserError(
            "Finalization stopped because curated-database names conflict "
            "with another project.\n\n"
            + "\n\n".join(messages)
            + "\n\nRename the corresponding entries in the examine "
            "manifests and repeat examine, extract, preprocess, and curate."
        )


def finalizer(
    name: str = typer.Argument(
        ...,
        help="Name of the cohort project to finalize.",
    ),
    progress: "ProgressManager | None" = None,
    purge_raw: bool = False,
) -> None:
    """Validate all curation manifests and update the curated database."""
    config = load_config()
    project_dir = get_projects_dir() / name
    curate_dir = project_dir / "curation_manifests" / "curate"

    require_existing_project(project_dir, name)
    preprocess_manifest = ensure_project_preprocessed(
        project_dir,
        config,
    )

    marker_manifests_dir = curate_dir / "markers"
    clinical_manifests_dir = curate_dir / "clinical"
    marker_manifests = discover_manifests(
        marker_manifests_dir,
        MARKER_MANIFEST_SUFFIX,
    )
    clinical_manifests = discover_manifests(
        clinical_manifests_dir,
        CLINICAL_MANIFEST_SUFFIX,
    )

    if not marker_manifests:
        raise CuratorUserError(
            "No marker curation manifests were found.\n\n"
            f"Expected review files under:\n  {marker_manifests_dir}\n\n"
            "Run the curation step first:\n"
            f"  imc-curator curate {name}"
        )

    marker_sources = [
        (path, read_csv(path)[1])
        for path in marker_manifests
    ]
    clinical_sources = [
        (path, read_csv(path)[1])
        for path in clinical_manifests
    ]

    problems = check_approval(marker_manifests + clinical_manifests)
    proceed = False

    if problems:
        typer.echo("These manifests still contain unapproved rows:")
        for problem in problems:
            typer.echo(f"- {problem}")
        prompt_context = (
            progress.pause()
            if progress is not None
            else nullcontext()
        )
        with prompt_context:
            answer = typer.prompt(
                'To continue with suggestions without approval, '
                'type "proceed"',
                default="",
                show_default=False,
            )
        if answer.strip().lower() != "proceed":
            typer.echo("Finalization cancelled.")
            raise typer.Exit(code=1)
        proceed = True

    _validate_final_mappings(marker_sources, clinical_sources, proceed)

    marker_names_path = get_curated_file_path(
        config,
        "global_marker_names_file",
    )
    marker_channels_path = get_curated_file_path(
        config,
        "global_marker_channels_file",
    )
    clinical_values_path = get_curated_file_path(
        config,
        "global_clinical_values_file",
    )
    image_clinical_path = get_curated_file_path(
        config,
        "global_image_clinical_file",
    )
    image_register_path = get_curated_file_path(
        config,
        "global_image_register_file",
    )
    all_images_dir = get_curated_subdir(
        config,
        "global_images_subdir",
    )
    curated_split_dir = get_curated_subdir(
        config,
        "global_split_subdir",
    )
    relative_images_dir = config["project_file_system"][
        "processed_images_dir"
    ]

    processed_images_dir = get_processed_images_dir(
        project_dir,
        config,
    )
    panel_map_path = (
        project_dir
        / "curation_manifests"
        / "extract"
        / "image_panel_map.csv"
    )

    clinical_match_files = sorted(
        (
            project_dir
            / "metadata"
            / "clinical"
            / "selected"
        ).glob("*_image_clinical_matches.csv")
    )
    extracted_marker_files = sorted(
        (
            project_dir
            / "metadata"
            / "markers"
            / "selected"
        ).glob("*.csv")
    )
    preprocessing_by_image = {
        str(item.get("output", "")): str(
            item.get("signature", "")
        )
        for item in preprocess_manifest.get("images", [])
        if isinstance(item, dict)
    }

    all_marker_rows = [
        row
        for _, rows in marker_sources
        for row in rows
    ]
    all_clinical_rows = [
        row
        for _, rows in clinical_sources
        for row in rows
    ]
    cohort_names = {
        row.get("cohort", "").strip() or name
        for row in all_clinical_rows
    }
    panel_names = {
        Path(path).stem for path in extracted_marker_files
    }
    _validate_project_name_conflicts(
        config,
        name,
        cohort_names,
        panel_names,
    )

    update_global_marker_names(marker_names_path, all_marker_rows)
    update_global_clinical_values(
        clinical_values_path,
        all_clinical_rows,
        cohort=name,
        proceed=proceed,
        allowed_existing_cohorts=cohort_names,
    )
    update_global_image_clinical(
        image_clinical_path,
        clinical_match_files,
        clinical_sources,
        project_name=name,
        relative_images_dir=relative_images_dir,
        source_images_dir=config["project_file_system"][
            "selected_images_dir"
        ],
        proceed=proceed,
    )
    update_global_image_register(
        image_register_path,
        all_images_dir,
        project_dir,
        processed_images_dir,
        panel_map_path,
        image_clinical_path,
        project_name=name,
        relative_images_dir=relative_images_dir,
        preprocessing_by_image=preprocessing_by_image,
        preprocessing_manifest=project_preprocess_manifest_path(
            project_dir
        ).relative_to(project_dir).as_posix(),
    )
    add_paths_to_image_clinical(
        image_clinical_path,
        image_register_path,
    )
    update_global_image_split(
        curated_split_dir,
        all_images_dir,
        image_register_path,
    )
    update_global_marker_channels(
        marker_channels_path,
        marker_names_path,
        extracted_marker_files,
        marker_sources,
        allowed_existing_columns=panel_names,
    )

    if purge_raw:
        raw_dir = project_dir / "data" / "raw"
        if raw_dir.is_dir():
            shutil.rmtree(raw_dir)
            typer.echo(f"Deleted {raw_dir}")
    else:
        prompt_context = (
            progress.pause()
            if progress is not None
            else nullcontext()
        )
        with prompt_context:
            answer = typer.prompt(
                "The analysis-ready files are under data/processed. "
                "Delete data/raw/source and data/raw/unpacked? "
                "data/raw/selected will be retained for reprocessing. "
                "YES/no",
                default="yes",
                show_default=False,
            )
        if answer.strip().lower() in {"yes", "y"}:
            unpacked_dir = (
                project_dir
                / config["project_file_system"]["unpacked_images_dir"]
            )
            source_dir = get_raw_source_dir(
                project_dir=project_dir,
                config=config,
            )
            for directory in (source_dir, unpacked_dir):
                if directory.is_dir():
                    shutil.rmtree(directory)
                    typer.echo(f"Deleted {directory}")

    typer.echo(f"Finalization completed for project: {name}")
    typer.echo(f"Marker manifests processed: {len(marker_manifests)}")
    typer.echo(f"Clinical manifests processed: {len(clinical_manifests)}")
    typer.echo(
        f"Marker tables processed: {len(extracted_marker_files)}"
    )
