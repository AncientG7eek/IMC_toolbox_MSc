import shutil
from pathlib import Path

import pandas as pd
import typer

from imc_curator.config import (
    get_curated_file_path,
    get_curated_subdir,
    get_projects_dir,
    load_config,
)
from imc_curator.completion import complete_datasets
from imc_curator.error_handling import require_existing_project


def delete_dataset(
    name: str = typer.Argument(
        ...,
        help="Project name to delete from data and the curated database.",
        autocompletion=complete_datasets,
    ),
) -> None:
    """Delete a project directory and its curated-database references."""
    project_dir = get_projects_dir() / name
    require_existing_project(project_dir, name)

    confirmed = typer.confirm(
        f"Delete project '{name}' and remove it from the curated database?",
        default=False,
    )
    if not confirmed:
        typer.echo("Deletion cancelled.")
        raise typer.Exit(code=1)

    config = load_config()
    register_path = get_curated_file_path(
        config,
        "global_image_register_file",
    )
    image_clinical_path = get_curated_file_path(
        config,
        "global_image_clinical_file",
    )
    clinical_values_path = get_curated_file_path(
        config,
        "global_clinical_values_file",
    )
    marker_channels_path = get_curated_file_path(
        config,
        "global_marker_channels_file",
    )
    all_images_dir = get_curated_subdir(
        config,
        "global_images_subdir",
    )
    split_dir = get_curated_subdir(
        config,
        "global_split_subdir",
    )

    removed_global_names: set[str] = set()
    removed_relative_paths: set[str] = set()
    removed_panels: set[str] = set()
    removed_cohorts: set[str] = set()
    remaining_global_names: set[str] = set()
    remaining_panels: set[str] = set()
    has_image_register = register_path.is_file()

    if has_image_register:
        register = pd.read_csv(register_path)
        removed_rows = register[
            register["project_name"].astype(str) == name
        ]
        removed_global_names = {
            Path(value).name
            for value in removed_rows["global_path"].dropna().astype(str)
        }
        removed_relative_paths = set(
            removed_rows["relative_path"].dropna().astype(str)
        )
        removed_panels = set(
            removed_rows["panel_name"].dropna().astype(str)
        )
        removed_cohorts = set(
            removed_rows["cohort_name"].dropna().astype(str)
        )

    if image_clinical_path.is_file():
        image_clinical = pd.read_csv(image_clinical_path)
        removed_image_rows = image_clinical[
            image_clinical["relative_path"].astype(str).str.startswith(
                f"{name}/"
            )
        ]
        removed_cohorts.update(
            removed_image_rows["Cohort"].dropna().astype(str)
        )

    shutil.rmtree(project_dir)

    if has_image_register:
        register = pd.read_csv(register_path)
        register = register[
            register["project_name"].astype(str) != name
        ]
        register.to_csv(register_path, index=False)
        remaining_global_names = {
            Path(value).name
            for value in register["global_path"].dropna().astype(str)
        }
        remaining_panels = set(
            register["panel_name"].dropna().astype(str)
        )

    if image_clinical_path.is_file():
        image_clinical = pd.read_csv(image_clinical_path)
        image_clinical = image_clinical[
            ~image_clinical["relative_path"].astype(str).isin(
                removed_relative_paths
            )
        ]
        image_clinical.to_csv(image_clinical_path, index=False)

    if clinical_values_path.is_file():
        remaining_cohorts = set()
        if image_clinical_path.is_file():
            image_clinical = pd.read_csv(image_clinical_path)
            remaining_cohorts = set(
                image_clinical["Cohort"].dropna().astype(str)
            )
        clinical_values = pd.read_csv(clinical_values_path)
        clinical_values = clinical_values[
            ~clinical_values["Cohort"].astype(str).isin(
                removed_cohorts - remaining_cohorts
            )
        ]
        clinical_values.to_csv(clinical_values_path, index=False)

    if marker_channels_path.is_file():
        marker_channels = pd.read_csv(marker_channels_path)
        columns_to_drop = []
        if has_image_register:
            columns_to_drop = [
                column
                for column in marker_channels.columns
                if column != "Marker Name"
                and column not in remaining_panels
            ]
        if columns_to_drop:
            marker_channels = marker_channels.drop(
                columns=columns_to_drop
            )
            typer.echo(
                "Removed stale marker-panel columns: "
                + ", ".join(columns_to_drop)
            )
        panel_columns = [
            column
            for column in marker_channels.columns
            if column != "Marker Name"
        ]
        if panel_columns:
            has_channel = marker_channels[panel_columns].apply(
                lambda column: (
                    column.notna()
                    & column.astype(str).str.strip().ne("")
                )
            )
            marker_channels = marker_channels[has_channel.any(axis=1)]
        else:
            marker_channels = marker_channels.iloc[0:0]
        marker_channels.to_csv(marker_channels_path, index=False)

    for directory in (all_images_dir, split_dir):
        if not directory.is_dir():
            continue
        for path in list(directory.rglob("*")):
            stale_or_removed = (
                path.name in removed_global_names
                or (
                    has_image_register
                    and path.name not in remaining_global_names
                )
            )
            if path.is_symlink() and stale_or_removed:
                path.unlink()

    if split_dir.is_dir():
        directories = sorted(
            (
                path
                for path in split_dir.rglob("*")
                if path.is_dir() and not path.is_symlink()
            ),
            key=lambda path: len(path.parts),
            reverse=True,
        )
        for path in directories:
            try:
                path.rmdir()
            except OSError:
                pass

    typer.echo(
        f"Deleted project '{name}' and its curated-database references."
    )
