from pathlib import Path

import typer

from imc_curator.config import (
    get_projects_dir,
    get_selected_images_dir,
    load_config,
)
from imc_curator.completion import complete_datasets
from imc_curator.error_handling import require_existing_project
from imc_curator.errors import CuratorUserError
from imc_curator.progress_bar import ProgressManager
from imc_curator.services.processing.project_preprocessing import (
    preprocess_project_images,
)


def preprocess(
    name: str | None = typer.Argument(
        None,
        help="Name of the project whose images should be preprocessed.",
        autocompletion=complete_datasets,
    ),
    all_projects: bool = typer.Option(
        False,
        "--all",
        help="Preprocess every project that has data/raw/selected.",
    ),
    config_file: Path = typer.Option(
        None,
        "--config",
        help=(
            "TOML preprocessing config. Defaults to preprocessing.toml "
            "in the curated database."
        ),
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help=(
            "Regenerate data/processed from data/raw/selected, overwriting "
            "existing outputs."
        ),
    ),
) -> None:
    """Create the analysis-ready images for one project."""
    config = load_config()
    projects_dir = get_projects_dir()
    if all_projects and name:
        raise CuratorUserError(
            "Choose one project or --all, not both."
        )
    if not all_projects and not name:
        raise CuratorUserError(
            "Provide a project name or use --all.\n\n"
            "Examples:\n"
            "  imc-curator preprocess baker_2026\n"
            "  imc-curator preprocess --all"
        )

    if all_projects:
        project_dirs = sorted(
            (
                path
                for path in projects_dir.iterdir()
                if path.is_dir()
                and get_selected_images_dir(path, config).is_dir()
            ),
            key=lambda path: path.name.casefold(),
        )
        if not project_dirs:
            raise CuratorUserError(
                "No projects with data/raw/selected were found.\n\n"
                f"Projects directory:\n  {projects_dir}"
            )
    else:
        project_dirs = [projects_dir / name]
        require_existing_project(project_dirs[0], name)

    with ProgressManager() as progress:
        for project_dir in project_dirs:
            typer.echo(f"Preprocessing project: {project_dir.name}")
            result = preprocess_project_images(
                project_dir,
                config,
                config_file=config_file,
                force=force,
                progress=progress,
            )
            typer.echo(result.report)
