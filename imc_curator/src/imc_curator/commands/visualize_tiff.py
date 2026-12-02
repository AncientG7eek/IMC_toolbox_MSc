"""CLI command for multichannel TIFF visualisation."""

from pathlib import Path

import typer

from imc_curator.errors import CuratorUserError


def visualize_tiff(
    tiff: Path = typer.Argument(
        ...,
        help="Path to the multichannel TIFF image.",
    ),
    z_index: int = typer.Option(
        0,
        "--z-index",
        help="Z plane to render when the TIFF contains multiple Z planes.",
    ),
    rgb: list[int] = typer.Option(
        None,
        "--rgb",
        help="Three channel indices for an optional RGB composite.",
    ),
    save_channels: bool = typer.Option(
        False,
        "--save-channels",
        help="Also write one grayscale PNG for each channel.",
    ),
    project_name: str = typer.Option(
        None,
        "--project-name",
        help=(
            "Override the inferred project name when the TIFF is outside "
            "the configured projects directory."
        ),
    ),
) -> None:
    """Render a TIFF contact sheet and optional channel PNGs."""

    try:
        from imc_curator.tools.visualize_tiff import visualize_tiff as run
    except ModuleNotFoundError as error:
        if error.name in {"matplotlib", "PIL"}:
            raise CuratorUserError(
                "TIFF visualisation dependencies are not installed.\n\n"
                "Install them with:\n"
                "  pip install -e '.[visualization]'"
            ) from None
        raise

    if rgb is not None and len(rgb) != 3:
        raise CuratorUserError(
            "--rgb requires exactly three channel indices."
        )

    output_dir = run(
        tiff,
        z_index=z_index,
        rgb_channels=tuple(rgb) if rgb is not None else None,
        save_channel_images=save_channels,
        project_name=project_name,
    )
    typer.echo(f"Visualisations written to:\n  {output_dir}")
