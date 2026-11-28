from __future__ import annotations

import io
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import tifffile
import torch

from clinical_benchmark.classical.benchmark import (
    _table_matrix,
    prepare_feature_cache,
    run_classical_benchmark,
)
from clinical_benchmark.classical.abmil_bag_benchmark import run_bag_benchmark
from clinical_benchmark.classical.cell_masks import (
    _apply_mask_maps,
    _candidate_mask_stems,
    _image_cell_components,
    _mask_index,
    _patient_cell_features,
)
from clinical_benchmark.classical.config import ClassicalBenchmarkConfig
from clinical_benchmark.classical.crop_features import (
    CropInstanceTable,
    _load_cache as load_crop_cache,
    _write_cache as write_crop_cache,
    crop_marker_instance_features,
)
from clinical_benchmark.classical.features import (
    SampleFeatureTable,
    _crop_marker_features,
    build_joined_mean_tables,
    extract_crop_marker_tables,
    feature_cache_key,
    load_cell_feature_tables,
    pool_bag,
)
from clinical_benchmark.classical.models import (
    available_model_names,
    build_model_specs,
    fit_and_predict,
)
from clinical_benchmark.classical.single_cells import (
    ObservationSummary,
    _discover_sources,
    _load_panel_markers,
    _patient_feature_vector,
    _read_csv,
    extract_single_cell_tables,
)
from clinical_benchmark.config import BenchmarkConfig
from clinical_benchmark.data import BagRecord, BenchmarkTask, CropRef


class ClassicalFeatureTests(unittest.TestCase):
    def test_per_crop_handcrafted_features_preserve_crop_instances(self) -> None:
        crops = torch.tensor(
            [
                [
                    [[0.0, 1.0], [2.0, 3.0]],
                    [[2.0, 3.0], [4.0, 5.0]],
                ],
                [
                    [[2.0, 3.0], [4.0, 5.0]],
                    [[4.0, 5.0], [6.0, 7.0]],
                ],
            ]
        )
        values, names = crop_marker_instance_features(
            crops,
            ["CD3", "CD8a"],
        )
        self.assertEqual(values.shape, (2, 10))
        self.assertEqual(len(names), 10)
        self.assertEqual(names[0], "marker_CD3__mean")
        self.assertEqual(names[1], "marker_CD8a__mean")
        self.assertEqual(names[-1], "marker_CD8a__q90")
        self.assertLess(values[0, 0], values[1, 0])

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "crop_instances.npz"
            table = CropInstanceTable(
                values={
                    "sample-a": values[:1],
                    "sample-b": values[1:],
                },
                feature_names=names,
            )
            write_crop_cache(path, table)
            loaded = load_crop_cache(path)
            assert loaded is not None
            self.assertEqual(set(loaded.values), {"sample-a", "sample-b"})
            np.testing.assert_allclose(
                loaded.values["sample-b"],
                values[1:],
            )

    def test_joined_mean_concatenates_embedding_and_handcrafted(self) -> None:
        bag = BagRecord(
            sample_id="demo:patient:p1",
            dataset="demo",
            split="train",
            image_name="p1",
            image_path=None,
            patient_id="p1",
            label=0,
            label_value="0",
            crops=(CropRef(coords0=(0, 0), coords1=(1, 1)),),
        )
        task = BenchmarkTask(
            dataset="demo",
            feature="Grade",
            class_names=("0", "1"),
            bags=(bag,),
            labels=np.array([0], dtype=np.int64),
            patient_ids=("p1",),
        )
        frozen = {
            "demo": SampleFeatureTable(
                values={
                    bag.sample_id: np.array(
                        [[1.0, 2.0], [3.0, 4.0]],
                        dtype=np.float32,
                    )
                },
                feature_names=("embedding_0", "embedding_1"),
            )
        }
        handcrafted = {
            "demo": SampleFeatureTable(
                values={bag.sample_id: np.array([10.0], dtype=np.float32)},
                feature_names=("marker_mean",),
            )
        }
        joined, warnings = build_joined_mean_tables(
            [task],
            frozen,
            handcrafted,
        )
        self.assertFalse(warnings)
        np.testing.assert_allclose(
            joined["demo"].values[bag.sample_id],
            [2.0, 3.0, 10.0],
        )
        self.assertEqual(
            joined["demo"].feature_names,
            ("embedding_0", "embedding_1", "marker_mean"),
        )

    def test_joined_fixed_vector_does_not_require_bag_pooling(self) -> None:
        bag = BagRecord(
            sample_id="demo:patient:p1",
            dataset="demo",
            split="train",
            image_name="p1",
            image_path=None,
            patient_id="p1",
            label=0,
            label_value="0",
            crops=(CropRef(coords0=(0, 0), coords1=(1, 1)),),
        )
        task = BenchmarkTask(
            dataset="demo",
            feature="Grade",
            class_names=("0", "1"),
            bags=(bag,),
            labels=np.array([0], dtype=np.int64),
            patient_ids=("p1",),
        )
        table = SampleFeatureTable(
            values={bag.sample_id: np.array([1.0, 2.0, 3.0])},
            feature_names=("embedding_0", "embedding_1", "marker_mean"),
        )
        matrix = _table_matrix(table, task, "mean")
        np.testing.assert_allclose(matrix, [[1.0, 2.0, 3.0]])

    def test_single_cell_csv_supports_cp1252_headers(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "cells.csv"
            path.write_bytes(b"ImageNumber,Size_\xb0m\n1,2.5\n")
            frame = _read_csv(path)
            self.assertIn("Size_°m", frame.columns)

    def test_single_cell_discovery_ignores_hidden_metadata_csvs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "._86_A_Cells.csv").write_bytes(b"junk")
            (root / "._86_A_Image.csv").write_bytes(b"junk")
            pd.DataFrame({"ImageNumber": [1]}).to_csv(
                root / "86_A_Cells.csv",
                index=False,
            )
            pd.DataFrame({"ImageNumber": [1]}).to_csv(
                root / "86_A_Image.csv",
                index=False,
            )
            danenberg, cords = _discover_sources([root])
            self.assertFalse(danenberg)
            self.assertEqual(len(cords), 1)
            self.assertEqual(cords[0][0].name, "86_A_Cells.csv")

    def test_panel_ignores_empty_isotope_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "panel.csv"
            pd.DataFrame(
                {
                    "Metal Tag": ["M1", "M2", "M3"],
                    "Clean_Target": ["CD3", None, "CD8"],
                }
            ).to_csv(path, index=False)
            markers, warnings = _load_panel_markers(path)
            self.assertEqual(markers, ["CD3", "CD8"])
            self.assertTrue(warnings)

    def test_single_cell_features_tolerate_empty_nearest_neighbors(self) -> None:
        observation = ObservationSummary(
            expression=np.ones((1, 1), dtype=np.float64),
            positive=np.ones((1, 1), dtype=bool),
            areas=np.array([10.0]),
            nearest=np.array([np.nan]),
            local_counts=np.array([0.0]),
            neighborhood=np.array([0.0]),
            phenotypes=np.array(["unknown"], dtype=object),
            flags=np.zeros((1, 0), dtype=np.float64),
            crop_area=100,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            values, names = _patient_feature_vector(
                [observation],
                ["CD3"],
                ["unknown"],
                [],
            )
        runtime_warnings = [
            warning
            for warning in caught
            if issubclass(warning.category, RuntimeWarning)
        ]
        self.assertFalse(runtime_warnings)
        index = names.index("nearest_neighbor_distance_mean")
        self.assertTrue(np.isnan(values[index]))

    def test_bag_pooling_is_deterministic_and_concatenated(self) -> None:
        bag = np.array(
            [
                [1.0, 2.0, 3.0],
                [3.0, 4.0, 5.0],
            ],
            dtype=np.float32,
        )
        mean = pool_bag(bag, "mean")
        all_stats = pool_bag(bag, "all_stats")
        np.testing.assert_allclose(mean, [2.0, 3.0, 4.0])
        self.assertEqual(len(all_stats), 15)
        np.testing.assert_allclose(all_stats[:3], mean)

    def test_crop_marker_features_have_stable_names(self) -> None:
        crops = torch.tensor(
            [
                [
                    [[0.0, 1.0], [2.0, 3.0]],
                    [[2.0, 3.0], [4.0, 5.0]],
                ],
                [
                    [[1.0, 2.0], [3.0, 4.0]],
                    [[3.0, 4.0], [5.0, 6.0]],
                ],
            ]
        )
        values, names = _crop_marker_features(crops, ["CD3", "CD8a"])
        self.assertEqual(len(values), 12)
        self.assertEqual(len(names), 12)
        self.assertEqual(names[0], "marker_CD3__mean")
        self.assertEqual(names[1], "marker_CD8a__mean")
        self.assertEqual(names[-1], "marker_CD8a__crop_mean_std")

    def test_cell_feature_table_aligns_sample_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "cells.csv"
            pd.DataFrame(
                {
                    "sample_id": ["demo:patient:a", "demo:patient:b"],
                    "cd3_fraction": [0.2, 0.4],
                    "neighbour_score": [1.0, 2.0],
                }
            ).to_csv(path, index=False)
            tables = load_cell_feature_tables([path])
            self.assertEqual(tables["demo"].feature_names, (
                "cd3_fraction",
                "neighbour_score",
            ))
            np.testing.assert_allclose(
                tables["demo"].values["demo:patient:b"],
                [0.4, 2.0],
            )

    def test_cell_mask_features_include_expression_and_spatial_stats(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            mask_path = root / "image.tiff"
            mask = np.zeros((8, 8), dtype=np.uint16)
            mask[0:2, 0:2] = 1
            mask[0:2, 4:6] = 2
            mask[4:6, 0:2] = 3
            mask[4:6, 4:6] = 4
            tifffile.imwrite(mask_path, mask)

            image = torch.zeros((2, 8, 8), dtype=torch.float32)
            image[0, mask == 1] = 1.0
            image[0, mask == 2] = 4.0
            image[0, mask == 3] = 1.0
            image[0, mask == 4] = 4.0
            image[1, mask == 1] = 1.0
            image[1, mask == 2] = 1.0
            image[1, mask == 3] = 5.0
            image[1, mask == 4] = 5.0
            components = _image_cell_components(
                image,
                mask,
                ["CD3", "CD8a"],
                [((0, 0), (8, 8))],
            )
            self.assertEqual(components["expression"].shape, (4, 2))
            self.assertEqual(components["positive"].shape, (4, 2))
            self.assertEqual(components["crop_area"], 64)
            np.testing.assert_allclose(components["areas"], [4, 4, 4, 4])
            self.assertTrue(np.isfinite(components["nearest"]).all())
            with self.assertRaisesRegex(
                ValueError,
                "minimum area",
            ):
                _image_cell_components(
                    image,
                    mask,
                    ["CD3", "CD8a"],
                    [((0, 0), (8, 8))],
                    minimum_cell_area=5,
                )

            bag = BagRecord(
                sample_id="demo:patient:p1",
                dataset="demo",
                split="train",
                image_name="p1",
                image_path=None,
                patient_id="p1",
                label=0,
                label_value="0",
                crops=(
                    CropRef(
                        coords0=(0, 0),
                        coords1=(8, 8),
                        image_name="image.tiff",
                        split="train",
                    ),
                ),
            )

            class FakeStore:
                @staticmethod
                def get(image_name: str, split: str):
                    del split
                    if image_name != "image.tiff":
                        raise AssertionError(image_name)
                    return image, torch.tensor([0, 1])

            values, names = _patient_cell_features(
                FakeStore(),  # type: ignore[arg-type]
                {"image": mask_path},
                bag,
                {0: "CD3", 1: "CD8a"},
            )
            self.assertEqual(len(values), len(names))
            self.assertIn("cell_count", names)
            self.assertIn("marker_CD3_positive_cell_fraction", names)
            self.assertIn(
                "marker_CD3__CD8a__positive_correlation",
                names,
            )

    def test_mask_mapping_links_renamed_image_to_old_cell_mask(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            mask_dir = root / "old-masks"
            mask_dir.mkdir()
            mask_path = mask_dir / "MB0000_64_CellMask.tiff"
            tifffile.imwrite(mask_path, np.ones((2, 2), dtype=np.uint16))
            mapping_path = root / "mapping.csv"
            pd.DataFrame(
                {
                    "new_image": ["/new/images/7250.tiff"],
                    "old_image": ["/old/images/MB0000_64.tiff"],
                }
            ).to_csv(mapping_path, index=False)

            masks, warnings = _mask_index([mask_dir])
            self.assertFalse(warnings)
            aliases, mapping_warnings = _apply_mask_maps(
                [mapping_path],
                masks,
            )
            self.assertFalse(mapping_warnings)
            self.assertEqual(aliases["7250"], mask_path.resolve())
            self.assertEqual(aliases["mb0000_64"], mask_path.resolve())

    def test_fullstack_name_derives_cellmask_stem(self) -> None:
        candidates = _candidate_mask_stems(
            "/old/images/MB0203_296_FullStack.tiff"
        )
        self.assertIn("mb0203_296_cellmask", candidates)

    def test_zip_mask_archive_extracts_and_aliases_base_stem(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            archive_path = root / "86_A_mask.zip"
            mask = np.zeros((4, 4), dtype=np.uint16)
            mask[0:2, 0:2] = 1
            mask_buffer = io.BytesIO()
            tifffile.imwrite(mask_buffer, mask)
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr(
                    "mask/"
                    "2020115_LC_NSCLC_TMA_86_A_s0_a54_ac_"
                    "ilastik_s2_Probabilitiescells_mask.tiff",
                    mask_buffer.getvalue(),
                )

            masks, warnings = _mask_index(
                [root],
                extraction_root=root / "extracted",
            )
            self.assertFalse(warnings)
            self.assertIn(
                "2020115_lc_nsclc_tma_86_a_s0_a54_ac",
                masks,
            )
            self.assertTrue(masks[
                "2020115_lc_nsclc_tma_86_a_s0_a54_ac"
            ].exists())

    def test_danenberg_single_cells_create_patient_features_and_cache(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            cells_path = root / "SingleCells.csv"
            rows = []
            for patient_index, patient_id in enumerate(("MB-0001", "MB-0002")):
                phenotype = (
                    "CD3+ T cells"
                    if patient_index == 0
                    else "CK+ CXCL12+"
                )
                for cell_index in range(6):
                    rows.append(
                        {
                            "ImageNumber": 1,
                            "ObjectNumber": cell_index + 1,
                            "metabric_id": patient_id,
                            "cellPhenotype": phenotype,
                            "is_tumour": int(patient_index == 0),
                            "CD3": 5.0 if patient_index == 0 else 0.5,
                            "ER": 1.0 if patient_index == 1 else 0.2,
                            "Location_Center_X": 5 + cell_index * 3,
                            "Location_Center_Y": 5 + cell_index * 2,
                            "AreaShape_Area": 20 + cell_index,
                        }
                    )
            pd.DataFrame(rows).to_csv(cells_path, index=False)
            bags = tuple(
                BagRecord(
                    sample_id=f"danenberg:patient:{patient_id}",
                    dataset="danenberg",
                    split="train",
                    image_name=patient_id,
                    image_path=None,
                    patient_id=patient_id,
                    label=index,
                    label_value=str(index),
                    crops=(
                        CropRef(coords0=(0, 0), coords1=(50, 50)),
                    ),
                )
                for index, patient_id in enumerate(("MB-0001", "MB-0002"))
            )
            task = BenchmarkTask(
                dataset="danenberg",
                feature="Grade",
                class_names=("0", "1"),
                bags=bags,
                labels=np.array([0, 1], dtype=np.int64),
                patient_ids=("MB-0001", "MB-0002"),
            )
            config = BenchmarkConfig(
                config_path=root / "config.yaml",
                checkpoint=root / "checkpoint.pth",
                architecture_config=root / "architecture.yaml",
                train_meta=root / "train.csv",
                test_meta=root / "test.csv",
                output_dir=root / "neural",
                datasets=("danenberg",),
                features=("Grade",),
            )
            tables, warnings = extract_single_cell_tables(
                config,
                [task],
                (cells_path,),
                root / "missing-panel.csv",
                root / "missing-map.csv",
                "Intensity_MeanMetric_",
                10,
                root / "cache",
                use_cache=True,
                cache_only=False,
            )
            self.assertFalse(warnings)
            self.assertEqual(set(tables["danenberg"].values), {"MB-0001", "MB-0002"})
            self.assertIn(
                "cell_phenotype_CD3_T_cells_fraction",
                tables["danenberg"].feature_names,
            )
            cached, cache_warnings = extract_single_cell_tables(
                config,
                [task],
                (cells_path,),
                root / "missing-panel.csv",
                root / "missing-map.csv",
                "Intensity_MeanMetric_",
                10,
                root / "cache",
                use_cache=True,
                cache_only=True,
            )
            self.assertFalse(cache_warnings)
            np.testing.assert_allclose(
                cached["danenberg"].values["MB-0001"],
                tables["danenberg"].values["MB-0001"],
            )

    def test_cords_single_cells_use_image_table_and_panel(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_dir = root / "cp_csv"
            source_dir.mkdir()
            panel = pd.DataFrame(
                {
                    "Metal Tag": [f"M{index}" for index in range(1, 44)],
                    "Clean_Target": [f"Marker{index}" for index in range(1, 44)],
                }
            )
            panel_path = source_dir / "panel.csv"
            panel.to_csv(panel_path, index=False)

            cells = pd.DataFrame(
                {
                    "ImageNumber": [1] * 8,
                    "AreaShape_Area": [20] * 8,
                    "Location_Center_X": [3, 6, 9, 12, 3, 6, 9, 12],
                    "Location_Center_Y": [3, 3, 3, 3, 8, 8, 8, 8],
                }
            )
            for index in range(1, 44):
                cells[
                    "Intensity_MeanIntensityCorrected_"
                    f"FullStackFiltered_c{index}"
                ] = index + np.arange(8, dtype=np.float32)
            cells.to_csv(source_dir / "86_A_Cells.csv", index=False)
            pd.DataFrame(
                {
                    "ImageNumber": [1],
                    "Metadata_acname": [
                        "wrong_batch_name"
                    ],
                    "FileName_FullStack": [
                        "2020115_LC_NSCLC_TMA_86_A_s0_a1_ac_full.tiff"
                    ],
                }
            ).to_csv(source_dir / "86_A_Image.csv", index=False)
            pd.DataFrame(
                {
                    "id": [1],
                    "source_path": [
                        "/old/2020115_LC_NSCLC_TMA_86_A/"
                        "2020115_LC_NSCLC_TMA_86_A.mcd"
                    ],
                }
            ).to_csv(source_dir / "86_A_acquisition_metadata.csv", index=False)
            image_map = root / "mapping.csv"
            pd.DataFrame(
                {
                    "dataset": ["cords"],
                    "tiff_path": [
                        "/old/2020115_LC_NSCLC_TMA_86_A/"
                        "2020115_LC_NSCLC_TMA_86_A_ac001.ome.tiff"
                    ],
                    "new_path": ["/new/7250.tiff"],
                }
            ).to_csv(image_map, index=False)
            bag = BagRecord(
                sample_id="cords:patient:86_1",
                dataset="cords",
                split="train",
                image_name="7250",
                image_path=None,
                patient_id="86_1",
                label=0,
                label_value="0",
                crops=(
                    CropRef(
                        coords0=(0, 0),
                        coords1=(20, 20),
                        image_name="/new/7250.tiff",
                        image_path=None,
                        split="train",
                    ),
                ),
            )
            task = BenchmarkTask(
                dataset="cords",
                feature="Grade",
                class_names=("0", "1"),
                bags=(bag,),
                labels=np.array([0], dtype=np.int64),
                patient_ids=("86_1",),
            )
            config = BenchmarkConfig(
                config_path=root / "config.yaml",
                checkpoint=root / "checkpoint.pth",
                architecture_config=root / "architecture.yaml",
                train_meta=root / "train.csv",
                test_meta=root / "test.csv",
                output_dir=root / "neural",
                datasets=("cords",),
                features=("Grade",),
            )
            tables, warnings = extract_single_cell_tables(
                config,
                [task],
                (source_dir,),
                panel_path,
                image_map,
                "Intensity_MeanIntensityCorrected_FullStackFiltered_c",
                10,
                root / "cache",
                use_cache=True,
                cache_only=False,
            )
            self.assertFalse(warnings)
            self.assertEqual(set(tables["cords"].values), {"86_1"})
            self.assertIn(
                "marker_Marker1_cell_expression_mean",
                tables["cords"].feature_names,
            )

    def test_every_estimator_produces_probabilities(self) -> None:
        generator = np.random.default_rng(7)
        features = generator.normal(size=(60, 8)).astype(np.float32)
        labels = np.repeat(np.arange(3), 20)
        features[labels == 1, 0] += 2.0
        features[labels == 2, 1] += 2.0
        groups = np.array([f"p{index}" for index in range(60)])
        specifications = build_model_specs(
            available_model_names(),
            class_weight="balanced",
            seed=42,
        )
        for specification in specifications:
            with self.subTest(model=specification.name):
                if specification.parameter_grid:
                    specification.build().set_params(
                        **{
                            parameter: values[0]
                            for parameter, values in specification.parameter_grid.items()
                        }
                    )
                result = fit_and_predict(
                    specification,
                    features[:40],
                    labels[:40],
                    groups[:40],
                    features[40:],
                    3,
                    tune=False,
                    inner_folds=3,
                    n_jobs=1,
                    tuning_seed=42,
                )
                self.assertEqual(result.probabilities.shape, (20, 3))
                np.testing.assert_allclose(
                    result.probabilities.sum(axis=1),
                    1.0,
                )
        tuned_specification = next(
            specification
            for specification in specifications
            if specification.name == "logistic_l2"
        )
        tuned_result = fit_and_predict(
            tuned_specification,
            features[:40],
            labels[:40],
            groups[:40],
            features[40:],
            3,
            tune=True,
            inner_folds=3,
            n_jobs=1,
            tuning_seed=42,
        )
        self.assertEqual(
            tuned_result.tuning_status,
            "nested_grouped_grid",
        )

    def test_feature_cache_key_is_shared_across_encoder_paths(self) -> None:
        bag = BagRecord(
            sample_id="demo:patient:p1",
            dataset="demo",
            split="train",
            image_name="p1",
            image_path=None,
            patient_id="p1",
            label=0,
            label_value="0",
            crops=(CropRef(coords0=(0, 0), coords1=(1, 1)),),
        )
        runtime = SimpleNamespace(
            panel_config={"markers": {"demo": ["CD3"]}},
            tokenizer_config={"CD3": 0},
            data_config={"normalization": "same"},
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            common = {
                "config_path": root / "config.yaml",
                "checkpoint": root / "checkpoint.pth",
                "train_meta": root / "train.csv",
                "test_meta": root / "test.csv",
                "output_dir": root / "results",
                "datasets": ("demo",),
                "features": ("Grade",),
            }
            first = BenchmarkConfig(
                architecture_config=root / "first.yaml",
                **common,
            )
            second = BenchmarkConfig(
                architecture_config=root / "second.yaml",
                **common,
            )
            self.assertEqual(
                feature_cache_key(first, "demo", (bag,), runtime, "test"),
                feature_cache_key(second, "demo", (bag,), runtime, "test"),
            )

    def test_cache_only_handcrafted_feature_miss_does_not_touch_images(self) -> None:
        bag = BagRecord(
            sample_id="demo:patient:p1",
            dataset="demo",
            split="train",
            image_name="p1",
            image_path=None,
            patient_id="p1",
            label=0,
            label_value="0",
            crops=(CropRef(coords0=(0, 0), coords1=(1, 1)),),
        )
        task = BenchmarkTask(
            dataset="demo",
            feature="Grade",
            class_names=("0", "1"),
            bags=(bag,),
            labels=np.array([0], dtype=np.int64),
            patient_ids=("p1",),
        )
        runtime = SimpleNamespace(
            panel_config={"markers": {"demo": ["CD3"]}},
            tokenizer_config={"CD3": 0},
            data_config={"normalization": "same"},
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config = BenchmarkConfig(
                config_path=root / "config.yaml",
                checkpoint=root / "checkpoint.pth",
                architecture_config=root / "architecture.yaml",
                train_meta=root / "train.csv",
                test_meta=root / "test.csv",
                output_dir=root / "results",
                datasets=("demo",),
                features=("Grade",),
            )
            with patch(
                "clinical_benchmark.classical.features.load_runtime_config",
                return_value=runtime,
            ):
                tables, warnings = extract_crop_marker_tables(
                    config,
                    [task],
                    root / "cache",
                    use_cache=True,
                    cache_only=True,
                )
            self.assertFalse(tables)
            self.assertTrue(any("missing" in warning for warning in warnings))

    def test_prepare_feature_cache_writes_manifest_without_models(self) -> None:
        bag = BagRecord(
            sample_id="demo:patient:p1",
            dataset="demo",
            split="train",
            image_name="p1",
            image_path=None,
            patient_id="p1",
            label=0,
            label_value="0",
            crops=(CropRef(coords0=(0, 0), coords1=(1, 1)),),
        )
        task = BenchmarkTask(
            dataset="demo",
            feature="Grade",
            class_names=("0", "1"),
            bags=(bag,),
            labels=np.array([0], dtype=np.int64),
            patient_ids=("p1",),
        )
        table = SampleFeatureTable(
            values={"demo:patient:p1": np.array([1.0, 2.0])},
            feature_names=("feature_a", "feature_b"),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base_config = BenchmarkConfig(
                config_path=root / "config.yaml",
                checkpoint=root / "checkpoint.pth",
                architecture_config=root / "architecture.yaml",
                train_meta=root / "train.csv",
                test_meta=root / "test.csv",
                output_dir=root / "neural",
                datasets=("demo",),
                features=("Grade",),
            )
            config = ClassicalBenchmarkConfig(
                output_dir=root / "classical",
                models=("prior",),
                representations=("handcrafted",),
                feature_cache_dir=root / "feature-cache",
                build_experiment_registry=False,
            )
            with patch(
                "clinical_benchmark.classical.benchmark.extract_crop_marker_tables",
                return_value=({"demo": table}, []),
            ):
                payload = prepare_feature_cache(
                    base_config,
                    [task],
                    config,
                )
            self.assertIn("handcrafted_crop/demo", payload["tables"])
            self.assertTrue(
                (root / "feature-cache" / "feature_cache_manifest.json").exists()
            )
            self.assertFalse(
                (root / "classical" / "benchmark_table.csv").exists()
            )
            with patch(
                "clinical_benchmark.classical.benchmark.extract_crop_marker_tables",
                return_value=({}, ["cache intentionally missing"]),
            ):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "Required feature caches are incomplete",
                ):
                    prepare_feature_cache(
                        base_config,
                        [task],
                        config,
                    )


class ClassicalBenchmarkTests(unittest.TestCase):
    def test_joined_abmil_runner_trains_and_writes_results(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bags = tuple(
                BagRecord(
                    sample_id=f"demo:patient:p{index}",
                    dataset="demo",
                    split="train",
                    image_name=f"p{index}",
                    image_path=None,
                    patient_id=f"p{index}",
                    label=index % 2,
                    label_value=str(index % 2),
                    crops=(
                        CropRef(coords0=(0, 0), coords1=(1, 1)),
                        CropRef(coords0=(0, 1), coords1=(1, 2)),
                    ),
                )
                for index in range(8)
            )
            task = BenchmarkTask(
                dataset="demo",
                feature="Grade",
                class_names=("0", "1"),
                bags=bags,
                labels=np.array([bag.label for bag in bags], dtype=np.int64),
                patient_ids=tuple(bag.patient_id for bag in bags),
            )
            frozen_values = {
                bag.sample_id: np.asarray(
                    [
                        [float(bag.label), 1.0, 0.5],
                        [float(bag.label), 0.5, 1.5],
                    ],
                    dtype=np.float32,
                )
                for bag in bags
            }
            crop_values = {
                bag.sample_id: np.asarray(
                    [
                        [float(bag.label), 2.0],
                        [float(bag.label), 3.0],
                    ],
                    dtype=np.float32,
                )
                for bag in bags
            }
            base_config = BenchmarkConfig(
                config_path=root / "benchmark.yaml",
                checkpoint=root / "checkpoint.pth",
                architecture_config=root / "architecture.yaml",
                train_meta=root / "train.csv",
                test_meta=root / "test.csv",
                output_dir=root / "neural-results",
                datasets=("demo",),
                features=("Grade",),
                num_folds=2,
                normalization="cv_train",
            )
            frozen_table = SampleFeatureTable(
                values=frozen_values,
                feature_names=("embedding_0", "embedding_1", "embedding_2"),
            )
            crop_table = CropInstanceTable(
                values=crop_values,
                feature_names=("marker_0", "marker_1"),
            )
            with (
                patch(
                    "clinical_benchmark.classical.abmil_bag_benchmark."
                    "load_frozen_embedding_tables",
                    return_value=({"demo": frozen_table}, []),
                ),
                patch(
                    "clinical_benchmark.classical.abmil_bag_benchmark."
                    "extract_crop_instance_tables",
                    return_value=({"demo": crop_table}, []),
                ),
            ):
                table = run_bag_benchmark(
                    base_config,
                    [task],
                    output_dir=root / "bag-results",
                    experiment_name="demo_bag_abmil",
                    feature_cache_dir=root / "cache",
                    representations=("joined",),
                    device_name="cpu",
                    num_folds=2,
                    seed=42,
                    num_epochs=1,
                    batch_size=4,
                )
            self.assertEqual(len(table), 1)
            self.assertEqual(table.iloc[0]["representation"], "joined")
            self.assertTrue(
                (root / "bag-results" / "bag_benchmark_table.csv").is_file()
            )
            self.assertTrue(
                (root / "bag-results" / "experiment_registry.csv").is_file()
            )

    def test_frozen_runner_writes_benchmark_and_oof_tables(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            embedding_path = root / "embeddings.npy"
            rows = []
            for patient_index in range(8):
                label = patient_index % 2
                offset = 4.0 if label else 0.0
                for crop_index in range(2):
                    rows.append(
                        np.array(
                            [
                                offset + patient_index * 0.1 + crop_index,
                                offset + 1.0,
                                -offset + patient_index,
                                crop_index,
                                0.5,
                            ],
                            dtype=np.float32,
                        )
                    )
            np.save(embedding_path, np.stack(rows))

            bags = []
            for patient_index in range(8):
                bag_index = patient_index * 2
                bags.append(
                    BagRecord(
                        sample_id=f"demo:patient:p{patient_index}",
                        dataset="demo",
                        split="train",
                        image_name=f"p{patient_index}",
                        image_path=None,
                        patient_id=f"p{patient_index}",
                        label=patient_index % 2,
                        label_value=str(patient_index % 2),
                        crops=(
                            CropRef(
                                coords0=(0, 0),
                                coords1=(1, 1),
                                embeddings_file=str(embedding_path),
                                embedding_idx=bag_index,
                            ),
                            CropRef(
                                coords0=(0, 1),
                                coords1=(1, 2),
                                embeddings_file=str(embedding_path),
                                embedding_idx=bag_index + 1,
                            ),
                        ),
                    )
                )
            task = BenchmarkTask(
                dataset="demo",
                feature="Grade",
                class_names=("0", "1"),
                bags=tuple(bags),
                labels=np.array([bag.label for bag in bags], dtype=np.int64),
                patient_ids=tuple(bag.patient_id for bag in bags),
            )
            base_config = BenchmarkConfig(
                config_path=root / "benchmark.yaml",
                checkpoint=root / "checkpoint.pth",
                architecture_config=root / "architecture.yaml",
                train_meta=root / "train.csv",
                test_meta=root / "test.csv",
                output_dir=root / "neural-results",
                datasets=("demo",),
                features=("Grade",),
                num_folds=2,
            )
            classical_config = ClassicalBenchmarkConfig(
                output_dir=root / "classical-results",
                models=("prior", "logistic_l2"),
                pooling_sets=("mean",),
                representations=("frozen",),
                num_folds=2,
                tune=False,
                n_jobs=1,
            )

            table = run_classical_benchmark(
                base_config,
                [task],
                classical_config,
            )

            self.assertEqual(len(table), 2)
            self.assertEqual(
                set(table["model"]),
                {"prior", "logistic_l2"},
            )
            self.assertTrue((table["oof_accuracy"] >= 0).all())
            self.assertTrue(
                (root / "classical-results" / "benchmark_table.csv").exists()
            )
            registry = pd.read_csv(
                root / "classical-results" / "experiment_registry.csv"
            )
            self.assertEqual(len(registry), 2)
            self.assertEqual(
                set(registry["mode"]),
                {"class_prior", "frozen_embeddings__mean"},
            )
            self.assertTrue(
                (
                    root
                    / "classical-results"
                    / "experiment_aggregate_summary.csv"
                ).exists()
            )
            oof = pd.read_csv(
                root / "classical-results" / "oof_predictions.csv"
            )
            self.assertEqual(len(oof), 16)
            self.assertIn("prob_class_1", oof.columns)

    def test_cached_source_features_run_without_source_images(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bags = tuple(
                BagRecord(
                    sample_id=f"demo:patient:p{index}",
                    dataset="demo",
                    split="train",
                    image_name=f"p{index}",
                    image_path=None,
                    patient_id=f"p{index}",
                    label=index % 2,
                    label_value=str(index % 2),
                    crops=(
                        CropRef(
                            coords0=(0, 0),
                            coords1=(4, 4),
                            image_name=f"p{index}.tiff",
                            split="train",
                        ),
                    ),
                )
                for index in range(8)
            )
            task = BenchmarkTask(
                dataset="demo",
                feature="Grade",
                class_names=("0", "1"),
                bags=bags,
                labels=np.array([bag.label for bag in bags], dtype=np.int64),
                patient_ids=tuple(bag.patient_id for bag in bags),
            )
            base_config = BenchmarkConfig(
                config_path=root / "benchmark.yaml",
                checkpoint=root / "checkpoint.pth",
                architecture_config=root / "architecture.yaml",
                train_meta=root / "train.csv",
                test_meta=root / "test.csv",
                output_dir=root / "neural-results",
                datasets=("demo",),
                features=("Grade",),
                num_folds=2,
            )
            config = ClassicalBenchmarkConfig(
                output_dir=root / "classical-results",
                models=("prior", "logistic_l2"),
                pooling_sets=("mean",),
                representations=("handcrafted",),
                feature_cache_dir=root / "shared-cache",
                num_folds=2,
                tune=False,
                n_jobs=1,
                cache_only=True,
                require_complete_cache=True,
                build_experiment_registry=False,
            )
            cache_dir = root / "shared-cache"
            cache_dir.mkdir()
            pd.DataFrame(
                {
                    "sample_id": [bag.sample_id for bag in bags],
                    "marker_signal": [
                        float(bag.label) * 2.0 for bag in bags
                    ],
                }
            ).to_csv(
                cache_dir / "crop_marker_features_demo_cached.csv.gz",
                index=False,
                compression="gzip",
            )
            runtime = SimpleNamespace(
                panel_config={"markers": {"demo": ["CD3"]}},
                tokenizer_config={"CD3": 0},
                data_config={"normalization": "same"},
            )
            with patch(
                "clinical_benchmark.classical.features.load_runtime_config",
                return_value=runtime,
            ):
                table = run_classical_benchmark(
                    base_config,
                    [task],
                    config,
                )
            self.assertEqual(len(table), 2)
            handcrafted_rows = table[
                table["representation"].eq("handcrafted_crop")
            ]
            self.assertEqual(len(handcrafted_rows), 1)
            self.assertEqual(handcrafted_rows.iloc[0]["model"], "logistic_l2")


if __name__ == "__main__":
    unittest.main()
