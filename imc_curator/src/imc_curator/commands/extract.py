from typer import Argument

from imc_curator.config import (
    get_projects_dir,
    get_manifests_dir,
    get_unpacked_images_dir,
    get_selected_images_dir,
    get_selected_clinical_dir,
    get_panels_dir,
    load_config,
)
from imc_curator.services.discovery.extract.marker_parser import (
    extract_marker_tables,
)
from imc_curator.services.discovery.extract.clinical_parser import (
    extract_clinical_tables,
)
from imc_curator.services.discovery.extract.raw_tiff_extractor import (
    extract_raw_tiffs,
)
from imc_curator.services.discovery.extract.subset_tiffs import (
    subset_images,
)
from imc_curator.services.discovery.extract.validation import (
    validate_extract_regexes,
)
from imc_curator.services.discovery.extract.panel_map import (
    init_panel_map,
    remap_tiff_files,
)
from imc_curator.completion import complete_datasets
from imc_curator.error_handling import require_existing_project
from imc_curator.progress_bar import ProgressManager


def extract(
    name: str = Argument(
        ...,
        help="Name of the cohort project to extract metadata from.",
        autocompletion=complete_datasets,
    ),
) -> None:
    """
    Extract raw IMC images and panel metadata, plus marker and clinical tables.
    """
    config = load_config()
    projects_dir = get_projects_dir()
    project_dir = projects_dir / name

    require_existing_project(project_dir, name)

    curation_manifests_dir = get_manifests_dir(
        project_dir=project_dir,
        config=config,
    )

    images_output_dir = get_unpacked_images_dir(
        project_dir=project_dir,
        config=config,
    )
    selected_images_dir = get_selected_images_dir(
        project_dir=project_dir,
        config=config,
    )
    selected_clinical_dir = get_selected_clinical_dir(
        project_dir=project_dir,
        config=config,
    )

    panels_dir = get_panels_dir(
        project_dir=project_dir,
        config=config,
    )
    selected_panels_dir = panels_dir / "selected"

    examine_dir = curation_manifests_dir / "examine"
    extract_dir = curation_manifests_dir / "extract"

    validate_extract_regexes(examine_dir)

    selected_images_dir.mkdir(parents=True, exist_ok=True)
    panel_map_path = init_panel_map(extract_dir / "image_panel_map.csv")

    with ProgressManager() as progress:
        with progress.stage("Extracting raw IMC TIFFs"):
            raw_imc_report = extract_raw_tiffs(
                project_dir=project_dir,
                markers_dir=examine_dir / "markers",
                images_output_dir=images_output_dir,
                selected_images_dir=selected_images_dir,
                progress=progress,
            )

        with progress.stage("Extracting marker tables"):
            marker_report = extract_marker_tables(
                project_dir=project_dir,
                forms_dir=examine_dir / "markers",
                selected_panels_dir=selected_panels_dir,
                panel_map_path=panel_map_path,
                progress=progress,
            )

        with progress.stage("Subsetting image channels"):
            subset_report = subset_images(
                project_dir=project_dir,
                images_output_dir=images_output_dir,
                selected_images_dir=selected_images_dir,
                panel_map_path=panel_map_path,
                selected_panels_dir=selected_panels_dir,
                progress=progress,
            )

        remap_tiff_files(
            panel_map_path,
            images_output_dir,
            selected_images_dir,
            project_dir,
        )

        clinical_form_path = examine_dir / "clinical"

        if clinical_form_path.exists():
            with progress.stage("Extracting clinical tables"):
                clinical_report = extract_clinical_tables(
                    project_dir=project_dir,
                    forms_dir=clinical_form_path,
                    output_dir=selected_clinical_dir,
                    info_output_dir=extract_dir / "clinical",
                    images_dir=selected_images_dir,
                )
        else:
            clinical_report = (
                "Clinical extraction skipped: no clinical form found."
            )

    print(raw_imc_report)
    print(marker_report)
    print(subset_report)
    print(clinical_report)
    print(f"IMAGE PANEL MAP\n{panel_map_path.resolve()}")
