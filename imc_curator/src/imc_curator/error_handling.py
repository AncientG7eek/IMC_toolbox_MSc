"""Reusable validation and CLI rendering for expected curator errors."""

from __future__ import annotations

from functools import wraps
from pathlib import Path

import typer

from imc_curator.errors import CuratorUserError


def handle_user_errors(command):
    """Render expected workflow errors without a traceback."""

    @wraps(command)
    def wrapped(*args, **kwargs):
        try:
            return command(*args, **kwargs)
        except CuratorUserError as error:
            typer.secho(
                f"Error: {error}",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=error.exit_code) from None

    return wrapped


def require_existing_project(project_dir: Path, name: str) -> Path:
    """Validate that a named project exists under the projects directory."""

    if not project_dir.is_dir():
        raise CuratorUserError(
            f"Project with name {name!r} does not exist.\n\n"
            f"Expected project directory:\n  {project_dir}\n\n"
            "Create it with:\n"
            f"  imc-curator init --source <PATH_OR_URL> --name {name}"
        )
    return project_dir


def require_directory(
    path: Path,
    description: str,
    *,
    instruction: str | None = None,
) -> Path:
    """Validate that an expected directory exists."""

    if not path.is_dir():
        message = (
            f"{description} does not exist.\n\n"
            f"Expected directory:\n  {path}"
        )
        if instruction:
            message += f"\n\n{instruction}"
        raise CuratorUserError(message)
    return path


def require_file(
    path: Path,
    description: str,
    *,
    instruction: str | None = None,
) -> Path:
    """Validate that an expected file exists."""

    if not path.is_file():
        message = (
            f"{description} does not exist.\n\n"
            f"Expected file:\n  {path}"
        )
        if instruction:
            message += f"\n\n{instruction}"
        raise CuratorUserError(message)
    return path
