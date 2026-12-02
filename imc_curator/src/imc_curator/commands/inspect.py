from pathlib import Path

import typer

from imc_curator.config import get_projects_dir, get_raw_source_dir, load_config
from imc_curator.services.discovery.inspect.report import write_manifest
from imc_curator.services.discovery.inspect.scanner import discover
from imc_curator.file_tree_plotting import save_manifest_tree
from imc_curator.completion import complete_datasets
from imc_curator.error_handling import (
    require_directory,
    require_existing_project,
)



def inspect(
    name: str = typer.Argument(
        ...,
        help="Name of the cohort project to inspect.",
        autocompletion=complete_datasets,
    ),
):
    """Inspect the source dataset and generate a manifest."""

    config = load_config()
    projects_dir = get_projects_dir()
    project_dir = projects_dir / name

    require_existing_project(project_dir, name)

    source_dir = get_raw_source_dir(
        project_dir=project_dir,
        config=config,
    )

    require_directory(
        source_dir,
        "Source dataset directory",
        instruction=(
            "Check that the source data was imported during initialization."
        ),
    )

    typer.echo("")
    typer.echo(
        f"Inspecting dataset: {source_dir}"
    )
    typer.echo("")

    suggestions = discover(
        source_dir=source_dir, 
        project_dir=project_dir,
    )

    manifest_path = write_manifest(
        project_dir=project_dir,
        project_name=name,
        suggestions=suggestions,
    )

    typer.echo(
        f"Manifest written to:\n  {manifest_path}"
    )
    typer.echo("")

    tree_path = save_manifest_tree(
        manifest_path=manifest_path,
        project_dir=project_dir,
    )

    typer.echo("")
    typer.echo(
        f"Manifest file tree written to:\n  {tree_path}"
    )

    typer.echo("")
    typer.echo(
        "Review and edit the manifest before "
        "running validation."
    )
