from __future__ import annotations

import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from clinical_benchmark.config import BenchmarkConfig
from clinical_benchmark.foundation_models.base import (
    FoundationModelSpec,
)
from clinical_benchmark.foundation_models.dummy import (
    DummyFoundationAdapter,
)
from edoctor import (
    EdoctorHead,
    EdoctorMILHead,
    EdoctorSchema,
    GatedABMILMILHead,
    GatedABMILMultiTaskHead,
    beam_decode,
    edoctor_loss,
    greedy_decode,
)
from edoctor.profiles import (
    EdoctorEmbeddingDataset,
    EdoctorImageDataset,
    EdoctorProfile,
    EdoctorProfiles,
    load_profiles,
)
from edoctor.probabilities import save_probability_archive
from edoctor.analyze_full_matrix import _paired_patient_statistics
from edoctor.engine import _metrics_from_oof, _registry_fold_metrics, _train_frozen
from edoctor.compare import holm_adjust
from edoctor.schema import IGNORE_INDEX


def make_schema() -> EdoctorSchema:
    return EdoctorSchema.from_dict(
        {
            "tissue_type": {
                "classes": ["breast", "lung", "skin"],
            },
            "disease_type": {
                "parents": ["tissue_type"],
                "classes": [
                    "breast_carcinoma",
                    "lung_adenocarcinoma",
                    "nsclc",
                    "melanoma",
                ],
                "allowed_classes": {
                    "breast": ["breast_carcinoma"],
                    "lung": ["lung_adenocarcinoma", "nsclc"],
                    "skin": ["melanoma"],
                },
            },
            "grade": {
                "parents": ["tissue_type", "disease_type"],
                "conditional_head": True,
                "classes": ["grade_1", "grade_2", "grade_3"],
                "allowed_classes": {
                    "breast|breast_carcinoma": [
                        "grade_1",
                        "grade_2",
                        "grade_3",
                    ],
                    "lung|lung_adenocarcinoma": [
                        "grade_1",
                        "grade_2",
                        "grade_3",
                    ],
                    "lung|nsclc": ["grade_1", "grade_2", "grade_3"],
                    "skin|melanoma": ["grade_1", "grade_2", "grade_3"],
                },
            },
        }
    )


class EdoctorSchemaTests(unittest.TestCase):
    def test_schema_order_and_parent_masks(self) -> None:
        schema = make_schema()
        self.assertEqual(
            schema.order,
            ("tissue_type", "disease_type", "grade"),
        )
        disease = schema.features["disease_type"]
        self.assertEqual(
            disease.classes_for_parents(["lung"]),
            ("lung_adenocarcinoma", "nsclc"),
        )
        self.assertEqual(disease.classes_for_parents(["unknown"]), ())

    def test_profile_manifest_loads_labels_crops_and_images(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            train_dir = root / "data/train/demo/imgs"
            test_dir = root / "data/test/demo/imgs"
            train_dir.mkdir(parents=True)
            test_dir.mkdir(parents=True)
            rows = []
            profile_rows = []
            for split, directory in (("train", train_dir), ("test", test_dir)):
                for index in range(2):
                    image_name = f"{split}_{index}.npy"
                    np.save(
                        directory / image_name,
                        np.zeros((2, 32, 32), dtype=np.float32),
                    )
                    tissue = "lung" if index == 0 else "skin"
                    disease = "nsclc" if index == 0 else "melanoma"
                    rows.append(
                        {
                            "dataset": "demo",
                            "img_path": image_name,
                            "coords0": "(0, 0)",
                            "coords1": "(16, 16)",
                            "feature": "Grade",
                            "feature_value": "grade_1",
                        }
                    )
                    profile_rows.append(
                        {
                            "sample_id": f"demo:{image_name}",
                            "dataset": "demo",
                            "split": split,
                            "img_path": image_name,
                            "patient_id": f"patient_{split}_{index}",
                            "tissue_type": tissue,
                            "disease_type": disease,
                            "grade": "grade_1",
                        }
                    )
            train_meta = root / "train.csv"
            test_meta = root / "test.csv"
            frame = pd.DataFrame(rows)
            frame[frame.img_path.str.startswith("train_")].to_csv(
                train_meta, index=False
            )
            frame[frame.img_path.str.startswith("test_")].to_csv(
                test_meta, index=False
            )
            profile_path = root / "profiles.csv"
            pd.DataFrame(profile_rows).to_csv(profile_path, index=False)
            schema = make_schema()
            config = BenchmarkConfig(
                config_path=root / "config.yaml",
                checkpoint=root / "weights.pth",
                architecture_config=root / "architecture.yaml",
                train_meta=train_meta,
                test_meta=test_meta,
                output_dir=root / "results",
                datasets=("demo",),
                features=("Grade",),
                edoctor={
                    "schema": str(root / "schema.yaml"),
                    "profile_table": str(profile_path),
                    "primary_feature": "disease_type",
                },
            )
            profiles = load_profiles(config, schema)
            self.assertEqual(len(profiles), 4)
            self.assertEqual(profiles.profiles[0].labels["tissue_type"], 1)

            adapter = DummyFoundationAdapter()
            runtime = adapter.load_runtime(
                FoundationModelSpec(
                    adapter=(
                        "clinical_benchmark.foundation_models.dummy:"
                        "DummyFoundationAdapter"
                    ),
                    options={
                        "image_roots": {
                            "train": str(root / "data/train"),
                            "test": str(root / "data/test"),
                        }
                    },
                ),
                config,
            )
            dataset = EdoctorImageDataset(profiles, runtime)
            item = dataset[0]
            self.assertEqual(item["crops"].shape, (1, 2, 16, 16))
            self.assertIn("disease_type", item["labels"])

            frozen_config = BenchmarkConfig(
                **{
                    **config.__dict__,
                    "num_folds": 2,
                    "num_epochs": 1,
                    "patience": 1,
                    "batch_size": 2,
                }
            )
            embeddings = tuple(
                torch.randn(1, 8) for _ in profiles.profiles
            )
            external_dataset = EdoctorEmbeddingDataset(profiles, embeddings)
            external_loader = torch.utils.data.DataLoader(
                external_dataset,
                batch_size=2,
                collate_fn=EdoctorEmbeddingDataset.collate,
            )
            folds, oof, external = _train_frozen(
                profiles,
                embeddings,
                schema,
                frozen_config,
                torch.device("cpu"),
                {
                    "attention_heads": 1,
                    "attention_hidden_dim": 4,
                    "context_dim": 4,
                    "hidden_dim": 8,
                    "known_parents": ("tissue_type",),
                },
                external_loader=external_loader,
            )
            self.assertEqual(len(folds), 2)
            self.assertEqual(len(oof), 4)
            self.assertEqual(len(external), 8)

    def test_pooled_folds_match_tissue_only_fold_assignments(self) -> None:
        schema = EdoctorSchema.from_dict(
            {"grade": {"classes": ["low", "high"]}}
        )
        profiles = tuple(
            EdoctorProfile(
                sample_id=f"{dataset}:patient:{index}",
                dataset=dataset,
                split="both",
                img_path=str(index),
                patient_id=str(index),
                crops=(),
                labels={"grade": index % 2},
            )
            for dataset in ("cords", "danenberg")
            for index in range(8)
        )
        pooled = EdoctorProfiles(profiles, schema)
        pooled_assignment = {}
        for fold, (_train, evaluation) in enumerate(
            pooled.folds(4, 42, "grade", align_by_dataset=True)
        ):
            for index in evaluation:
                pooled_assignment[pooled.profiles[int(index)].sample_id] = fold

        for dataset in ("cords", "danenberg"):
            subset = EdoctorProfiles(
                tuple(
                    profile
                    for profile in profiles
                    if profile.dataset == dataset
                ),
                schema,
            )
            for fold, (_train, evaluation) in enumerate(
                subset.folds(4, 42, "grade")
            ):
                for index in evaluation:
                    sample_id = subset.profiles[int(index)].sample_id
                    self.assertEqual(pooled_assignment[sample_id], fold)


class EdoctorModelTests(unittest.TestCase):
    def test_holm_correction_is_monotonic_and_bounded(self) -> None:
        adjusted = holm_adjust([0.01, 0.04, 0.03])
        self.assertTrue(np.all(adjusted <= 1.0))
        self.assertTrue(np.all(np.diff(adjusted[[0, 2, 1]]) >= 0))
        self.assertAlmostEqual(float(adjusted[0]), 0.03)

    def test_teacher_forced_predictions_respect_parent_masks(self) -> None:
        schema = make_schema()
        model = EdoctorHead(
            schema,
            input_dim=8,
            context_dim=4,
            hidden_dim=16,
        )
        targets = {
            "tissue_type": torch.tensor([1, 2]),
            "disease_type": torch.tensor([2, 3]),
            "grade": torch.tensor([0, 2]),
        }
        outputs = model(torch.randn(2, 8), targets=targets, teacher_forcing=True)

        disease_mask = outputs["masks"]["disease_type"]
        self.assertTrue(disease_mask[0, 2])
        self.assertEqual(int(disease_mask[0].sum()), 2)
        self.assertTrue(disease_mask[1, 3])
        self.assertEqual(int(disease_mask[1].sum()), 1)

        loss, details = edoctor_loss(outputs, targets, schema)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(set(details["features"]), set(schema.order))

    def test_missing_parent_removes_child_loss(self) -> None:
        schema = make_schema()
        model = EdoctorHead(
            schema,
            input_dim=8,
            context_dim=4,
            hidden_dim=16,
        )
        targets = {
            "tissue_type": torch.tensor([1]),
            "disease_type": torch.tensor([IGNORE_INDEX]),
            "grade": torch.tensor([2]),
        }
        outputs = model(torch.randn(1, 8), targets=targets, teacher_forcing=True)
        _loss, details = edoctor_loss(outputs, targets, schema)
        self.assertNotIn("disease_type", details["features"])
        self.assertNotIn("grade", details["features"])

    def test_known_parent_overrides_predicted_parent(self) -> None:
        schema = make_schema()
        model = EdoctorHead(
            schema,
            input_dim=8,
            context_dim=4,
            hidden_dim=16,
        )
        captured: list[list[torch.Tensor]] = []

        def capture_context(
            _name: str,
            parent_indexes: list[torch.Tensor],
        ) -> torch.Tensor:
            captured.append(parent_indexes)
            return torch.zeros(1, 4)

        model._context = capture_context  # type: ignore[method-assign]
        model.feature_logits(
            "disease_type",
            torch.randn(1, 8),
            predictions={"tissue_type": torch.tensor([0])},
            parent_indices={"tissue_type": torch.tensor([1])},
        )
        self.assertEqual(int(captured[0][0].item()), 1)

    def test_matched_gated_abmil_outputs_edoctor_records(self) -> None:
        schema = EdoctorSchema.from_dict(
            {"grade": {"classes": ["low", "high"]}}
        )
        model = GatedABMILMILHead(
            schema,
            embedding_dim=8,
            hidden_dim=4,
            num_heads=2,
        )
        outputs = model(
            torch.randn(2, 5, 8),
            targets={"grade": torch.tensor([0, 1])},
        )
        self.assertEqual(outputs["logits"]["grade"].shape, (2, 2))
        self.assertEqual(outputs["probabilities"]["grade"].shape, (2, 2))
        self.assertEqual(outputs["predictions"]["grade"].shape, (2,))
        torch.testing.assert_close(
            outputs["probabilities"]["grade"].sum(dim=1),
            torch.ones(2),
        )
        loss, _details = edoctor_loss(
            outputs,
            {"grade": torch.tensor([0, 1])},
            schema,
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_multitask_abmil_has_independent_disease_and_grade_heads(
        self,
    ) -> None:
        schema = EdoctorSchema.from_dict(
            {
                "tissue_type": {
                    "classes": ["breast", "lung"],
                    "loss_weight": 0.0,
                },
                "disease_type": {
                    "parents": ["tissue_type"],
                    "classes": ["breast_subtype", "lung_subtype"],
                    "allowed_classes": {
                        "breast": ["breast_subtype"],
                        "lung": ["lung_subtype"],
                    },
                },
                "grade": {"classes": ["low", "high"]},
            }
        )
        model = GatedABMILMultiTaskHead(
            schema,
            embedding_dim=8,
            hidden_dim=4,
            num_heads=2,
        )
        targets = {
            "tissue_type": torch.tensor([0, 1]),
            "disease_type": torch.tensor([0, 1]),
            "grade": torch.tensor([0, 1]),
        }
        outputs = model(
            torch.randn(2, 5, 8),
            teacher_forcing=False,
            parent_indices={"tissue_type": targets["tissue_type"]},
        )
        self.assertEqual(set(outputs["logits"]), set(schema.feature_names))
        self.assertEqual(outputs["logits"]["grade"].shape, (2, 2))
        self.assertFalse(bool(outputs["masks"]["disease_type"][0, 1]))
        self.assertTrue(bool(outputs["masks"]["disease_type"][1, 1]))
        loss, _details = edoctor_loss(outputs, targets, schema)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_mil_head_and_path_decoding(self) -> None:
        schema = make_schema()
        model = EdoctorMILHead(
            schema,
            embedding_dim=8,
            attention_hidden_dim=4,
            attention_heads=2,
            context_dim=4,
            hidden_dim=16,
        )
        embeddings = torch.randn(1, 6, 8)
        mask = torch.tensor([[False, False, False, False, True, True]])
        targets = {
            "tissue_type": torch.tensor([1]),
            "disease_type": torch.tensor([2]),
            "grade": torch.tensor([1]),
        }
        outputs = model(embeddings, mask=mask, targets=targets)
        self.assertEqual(outputs["bag_vectors"].shape, (1, 16))
        self.assertEqual(outputs["attention"].shape, (1, 2, 6))

        greedy = greedy_decode(model.classifier, outputs["bag_vectors"])
        self.assertIn(
            greedy["tissue_type"],
            schema.features["tissue_type"].classes,
        )

        routes = beam_decode(
            model.classifier,
            outputs["bag_vectors"][0],
            beam_width=3,
        )
        self.assertTrue(routes)
        for route in routes:
            tissue = route.labels["tissue_type"]
            disease = route.labels["disease_type"]
            disease_spec = schema.features["disease_type"]
            self.assertIn(disease, disease_spec.classes_for_parents([tissue]))
            grade = route.labels["grade"]
            grade_spec = schema.features["grade"]
            self.assertIn(
                grade,
                grade_spec.classes_for_parents([tissue, disease]),
            )

    def test_hierarchical_metrics_include_exact_path(self) -> None:
        schema = make_schema()
        records = [
            {
                "sample_id": "a",
                "actual_tissue_type": "lung",
                "predicted_tissue_type": "lung",
                "actual_disease_type": "nsclc",
                "predicted_disease_type": "nsclc",
                "actual_grade": "grade_1",
                "predicted_grade": "grade_1",
                "joint_log_probability": -0.5,
            },
            {
                "sample_id": "b",
                "actual_tissue_type": "skin",
                "predicted_tissue_type": "skin",
                "actual_disease_type": "melanoma",
                "predicted_disease_type": "melanoma",
                "actual_grade": "grade_2",
                "predicted_grade": "grade_3",
                "joint_log_probability": -1.5,
            },
        ]
        metrics = _metrics_from_oof(records, schema)
        complete = metrics[metrics.feature == "__complete_path__"].iloc[0]
        self.assertAlmostEqual(float(complete.accuracy), 0.5)
        conditional = metrics[
            (metrics.feature == "disease_type")
            & (metrics.scope == "conditional")
        ]
        self.assertFalse(conditional.empty)

    def test_registry_fold_metrics_are_compatible(self) -> None:
        schema = make_schema()
        records = [
            {
                "sample_id": "a",
                "fold": 0,
                "actual_grade": "grade_1",
                "predicted_grade": "grade_1",
                "__probabilities_grade": [0.8, 0.1, 0.1],
            },
            {
                "sample_id": "b",
                "fold": 0,
                "actual_grade": "grade_3",
                "predicted_grade": "grade_1",
                "__probabilities_grade": [0.7, 0.2, 0.1],
            },
        ]
        metrics = _registry_fold_metrics(
            records,
            schema,
            target_feature="grade",
            dataset_name="all",
            head_name="edoctor_shared",
            mode="frozen",
        )
        self.assertEqual(
            list(metrics.columns),
            [
                "mode",
                "head",
                "dataset",
                "feature",
                "fold",
                "accuracy",
                "macro_f1",
                "auc",
                "average_precision",
            ],
        )
        self.assertEqual(len(metrics), 1)
        self.assertAlmostEqual(float(metrics.iloc[0]["accuracy"]), 0.5)

    def test_probability_archive_preserves_patient_fold_and_scores(
        self,
    ) -> None:
        schema = EdoctorSchema.from_dict(
            {"grade": {"classes": ["low", "high"]}}
        )
        records = [
            {
                "sample_id": "a",
                "fold": 0,
                "actual_grade": "low",
                "predicted_grade": "high",
                "__probabilities_grade": [0.4, 0.6],
            },
            {
                "sample_id": "b",
                "fold": 1,
                "actual_grade": "high",
                "predicted_grade": "high",
                "__probabilities_grade": [0.1, 0.9],
            },
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "scores.npz"
            save_probability_archive(records, schema, path)
            with np.load(path) as archive:
                self.assertEqual(archive["sample_id"].tolist(), ["a", "b"])
                self.assertEqual(archive["fold"].tolist(), [0, 1])
                np.testing.assert_allclose(
                    archive["probabilities_grade"],
                    [[0.4, 0.6], [0.1, 0.9]],
                )

    def test_patient_level_paired_test_detects_consistent_improvement(
        self,
    ) -> None:
        actual = np.asarray(["low", "high"] * 5)
        left = pd.DataFrame(
            {
                "sample_id": [f"p{index}" for index in range(10)],
                "actual_grade": actual,
                "predicted_grade": np.where(actual == "low", "high", "low"),
            }
        )
        right = left.copy()
        right["predicted_grade"] = actual
        result = _paired_patient_statistics(
            left,
            right,
            metric="macro_f1",
            seed=42,
            permutations=199,
            bootstrap=99,
        )
        self.assertAlmostEqual(float(result["patient_delta"]), 1.0)
        self.assertLess(float(result["patient_signflip_p"]), 0.01)
        self.assertGreater(float(result["patient_ci95_low"]), 0.0)


if __name__ == "__main__":
    unittest.main()
