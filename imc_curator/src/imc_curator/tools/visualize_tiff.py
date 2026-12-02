"""Render channel images and a contact sheet for a multichannel TIFF."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from PIL import Image

from imc_curator.config import (
    get_visualizations_dir,
    load_config,
    resolve_projects_dir,
)
from imc_curator.errors import CuratorUserError


def normalize_channel(
    image: np.ndarray,
    lower: float = 1,
    upper: float = 99.8,
) -> np.ndarray:
    """Scale channel intensities to 8-bit using percentile clipping."""

    image = image.astype(np.float32)
    low, high = np.percentile(image, [lower, upper])

    if high <= low:
        return np.zeros(image.shape, dtype=np.uint8)

    image = np.clip(image, low, high)
    image = (image - low) / (high - low)
    return (image * 255).astype(np.uint8)


def load_multichannel_tiff(
    tiff_path: Path,
    z_index: int = 0,
) -> np.ndarray:
    """Load a TIFF and return one Z plane in channel/Y/X order."""

    tiff_path = Path(tiff_path).expanduser()
    if not tiff_path.is_file():
        raise CuratorUserError(
            f"TIFF image does not exist:\n  {tiff_path}"
        )

    try:
        with tifffile.TiffFile(tiff_path) as tiff:
            if not tiff.series:
                raise CuratorUserError(
                    f"TIFF contains no image series:\n  {tiff_path}"
                )
            series = tiff.series[0]
            image = series.asarray()
            axes = series.axes
    except OSError as error:
        raise CuratorUserError(
            f"Could not read TIFF image:\n  {tiff_path}\n\n{error}"
        ) from None

    for axis_index in reversed(range(image.ndim)):
        if image.shape[axis_index] == 1:
            image = np.squeeze(image, axis=axis_index)
            axes = axes[:axis_index] + axes[axis_index + 1 :]

    if "Z" in axes:
        z_axis = axes.index("Z")
        z_size = image.shape[z_axis]
        if not 0 <= z_index < z_size:
            raise CuratorUserError(
                f"Invalid Z index {z_index} for {tiff_path}.\n\n"
                f"Valid indices are 0 to {z_size - 1}."
            )
        image = np.take(image, z_index, axis=z_axis)
        axes = axes.replace("Z", "")

    channel_axis = "C" if "C" in axes else "S" if "S" in axes else None
    missing_axes = {
        axis for axis in ("Y", "X") if axis not in axes
    }
    if channel_axis is None:
        missing_axes.add("C")
    if missing_axes:
        raise CuratorUserError(
            f"Could not identify channel, Y and X axes in:\n  {tiff_path}\n\n"
            f"Detected axes: {axes}\n"
            f"Detected shape: {image.shape}"
        )

    return np.transpose(
        image,
        [
            axes.index(channel_axis),
            axes.index("Y"),
            axes.index("X"),
        ],
    )


def prepare_channels(image: np.ndarray) -> list[np.ndarray]:
    """Normalize every channel for display."""

    return [
        normalize_channel(channel)
        for channel in image
    ]


def save_channels(
    channel_images: list[np.ndarray],
    output_dir: Path,
) -> None:
    """Save normalized channels as grayscale PNGs."""

    output_dir.mkdir(parents=True, exist_ok=True)
    for channel_index, normalized in enumerate(channel_images):
        Image.fromarray(normalized).save(
            output_dir / f"channel_{channel_index:03d}.png"
        )


def create_contact_sheet(
    channel_images: list[np.ndarray],
    output_dir: Path,
) -> Path:
    """Create one PNG containing all channel images in a grid."""

    if not channel_images:
        raise CuratorUserError("TIFF contains no channels to visualise.")

    output_dir.mkdir(parents=True, exist_ok=True)
    columns = min(4, len(channel_images))
    rows = int(np.ceil(len(channel_images) / columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(4 * columns, 4 * rows),
        squeeze=False,
    )

    for index, axis in enumerate(axes.flat):
        if index < len(channel_images):
            axis.imshow(channel_images[index], cmap="gray")
            axis.set_title(f"Channel {index}")
        axis.axis("off")

    figure.tight_layout()
    output_path = output_dir / "contact_sheet.png"
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return output_path


def create_rgb_composite(
    channel_images: list[np.ndarray],
    rgb_channels: tuple[int, int, int],
    output_dir: Path,
) -> Path:
    """Create an RGB composite using three selected channel indices."""

    if len(rgb_channels) != 3:
        raise CuratorUserError("Provide exactly three RGB channel indices.")

    for index in rgb_channels:
        if index < 0 or index >= len(channel_images):
            raise CuratorUserError(
                f"RGB channel index {index} does not exist.\n\n"
                f"Valid indices are 0 to {len(channel_images) - 1}."
            )

    rgb = np.stack(
        [channel_images[index] for index in rgb_channels],
        axis=-1,
    )
    output_path = output_dir / "rgb_composite.png"
    Image.fromarray(rgb).save(output_path)
    return output_path


def _lexical_absolute(path: Path) -> Path:
    """Return an absolute path without resolving symlinks."""

    return Path(os.path.abspath(os.fspath(path.expanduser())))


def _tiff_stem(path: Path) -> str:
    """Remove TIFF and optional OME suffixes from an image filename."""

    name = path.name
    for suffix in (".tiff", ".tif"):
        if name.casefold().endswith(suffix):
            name = name[: -len(suffix)]
            break
    if name.casefold().endswith(".ome"):
        name = name[:-4]
    return name


def infer_output_dir(
    tiff_path: Path,
    *,
    project_name: str | None = None,
    output_root: Path | None = None,
) -> Path:
    """Infer the project/TIFF output directory for a visualisation."""

    config = load_config()
    projects_dir = _lexical_absolute(resolve_projects_dir(config))
    tiff_path = _lexical_absolute(tiff_path)

    if project_name is None:
        try:
            relative = tiff_path.relative_to(projects_dir)
        except ValueError:
            raise CuratorUserError(
                "Could not infer the project name because the TIFF is "
                "outside the configured projects directory.\n\n"
                f"TIFF:\n  {tiff_path}\n\n"
                f"Projects directory:\n  {projects_dir}\n\n"
                "Move the TIFF under a project or provide --project-name."
            ) from None

        if len(relative.parts) < 2:
            raise CuratorUserError(
                "Could not infer the project name from the TIFF path.\n\n"
                f"TIFF:\n  {tiff_path}\n\n"
                "Provide --project-name explicitly."
            )
        project_name = relative.parts[0]

    root = (
        _lexical_absolute(output_root)
        if output_root is not None
        else get_visualizations_dir(config)
    )
    return root / project_name / _tiff_stem(tiff_path)


def visualize_tiff(
    tiff_path: Path,
    *,
    z_index: int = 0,
    rgb_channels: tuple[int, int, int] | None = None,
    save_channel_images: bool = False,
    project_name: str | None = None,
    output_root: Path | None = None,
) -> Path:
    """Generate a contact sheet and optional channel PNGs for one TIFF."""

    tiff_path = Path(tiff_path).expanduser()
    output_dir = infer_output_dir(
        tiff_path,
        project_name=project_name,
        output_root=output_root,
    )
    image = load_multichannel_tiff(tiff_path, z_index=z_index)
    channel_images = prepare_channels(image)
    if save_channel_images:
        save_channels(channel_images, output_dir)
    create_contact_sheet(channel_images, output_dir)

    if rgb_channels is not None:
        create_rgb_composite(channel_images, rgb_channels, output_dir)

    return output_dir
