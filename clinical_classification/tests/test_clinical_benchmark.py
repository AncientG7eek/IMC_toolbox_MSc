from __future__ import annotations

import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch

import clinical_benchmark.cli as benchmark_cli
from clinical_benchmark.comet_logging import redact_secrets
from clinical_benchmark.comet_logging import CometTracker
from clinical_benchmark.config import BenchmarkConfig
from clinical_benchmark.data import (
    BagRecord,
    BenchmarkTask,
    CropRef,
    FrozenBagDataset,
    ImageBagDataset,
    _PATCH_GRID_POSITION,
    _limit_crop_refs,
    compute_zscore_stats,
    load_tasks,
)
from clinical_benchmark.embedding_cache import EmbeddingCache
from clinical_benchmark.engine import (
    _finite_loss_value,
    _logreg_probabilities,
    _paired_delta_statistics,
    _probabilities_to_logits,
    load_runtime_config,
    run_benchmark,
)
from clinical_benchmark.heads import MeanPoolLinearHead, PaperGatedABMILHead
from clinical_benchmark.metrics import compute_metrics
from clinical_benchmark.foundation_models.base import (
    FoundationModelSpec,
)
from clinical_benchmark.foundation_models.dummy import (
    DummyFoundationAdapter,
)


class ClinicalBenchmarkDataTests(unittest.TestCase):
    def test_crop_limit_uses_central_square(self) -> None:
        crops = [
            CropRef(
                coords0=(0, 0),
                coords1=(8, 8),
                image_name=f"image__{row}_{column}",
            )
            for row in (0, 8, 16, 24, 32)
            for column in (0, 8, 16, 24, 32)
        ]
        selected = _limit_crop_refs(crops, 9)
        self.assertEqual(len(selected), 9)
        self.assertEqual(
            {
                _PATCH_GRID_POSITION.search(crop.image_name).groups()
                for crop in selected
            },
            {
                (str(row), str(column))
                for row in (8, 16, 24)
                for column in (8, 16, 24)
            },
        )

    def test_metadata_builds_image_bags_and_preserves_crops(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            embedding_path = root / "embeddings.npy"
            np.save(embedding_path, np.arange(12 * 4, dtype=np.float32).reshape(12, 4))

            rows = []
            for image_index, label in enumerate(("low", "high", "low", "high")):
                for crop_index in range(2):
                    rows.append(
                        {
                            "dataset": "demo",
                            "feature": "Grade",
                            "img_path": f"{image_index}.npy",
                            "patient": f"patient-{image_index}",
                            "feature_value": label,
                            "coords0": f"(0, {crop_index * 16})",
                            "coords1": f"(16, {(crop_index + 1) * 16})",
                            "embeddings_file": str(embedding_path),
                            "embedding_idx": image_index * 2 + crop_index,
                        }
                    )

            train_meta = root / "train.csv"
            test_meta = root / "test.csv"
            frame = pd.DataFrame(rows)
            frame.iloc[::2].to_csv(train_meta, index=False)
            frame.iloc[1::2].to_csv(test_meta, index=False)

            config = BenchmarkConfig(
                config_path=root / "config.yaml",
                checkpoint=root / "weights.pth",
                architecture_config=root / "architecture.yaml",
                train_meta=train_meta,
                test_meta=test_meta,
                output_dir=root / "results",
                datasets=("demo",),
                features=("Grade",),
                min_class_fraction=0.0,
                crop_size=(16, 16),
            )

            tasks = load_tasks(config)
            self.assertEqual(len(tasks), 1)
            task = tasks[0]
            self.assertEqual(task.class_names, ("high", "low"))
            self.assertEqual(len(task.bags), 4)
            self.assertTrue(all(len(bag.crops) == 2 for bag in task.bags))
            for train_indices, evaluation_indices in task.folds(2, 42):
                train_patients = {
                    task.patient_ids[index] for index in train_indices
                }
                evaluation_patients = {
                    task.patient_ids[index] for index in evaluation_indices
                }
                self.assertTrue(train_patients.isdisjoint(evaluation_patients))

            with self.assertRaisesRegex(ValueError, "expected"):
                load_tasks(replace(config, crop_size=(15, 15)))

            dataset = FrozenBagDataset(task)
            first = dataset[0]
            self.assertEqual(first["embeddings"].shape, (2, 4))

            collated = FrozenBagDataset.collate([dataset[0], dataset[1]])
            self.assertEqual(collated["embeddings"].shape, (2, 2, 4))
            self.assertFalse(collated["mask"].any())
            self.assertEqual(len(collated["sample_ids"]), 2)

            checkpoint = root / "weights.pth"
            checkpoint.write_bytes(b"test")
            adapter = DummyFoundationAdapter()
            runtime = adapter.load_runtime(
                FoundationModelSpec(
                    adapter=(
                        "clinical_benchmark.foundation_models.dummy:"
                        "DummyFoundationAdapter"
                    ),
                    checkpoint=checkpoint,
                ),
                config,
            )
            messages: list[str] = []
            cache = EmbeddingCache(
                {
                    "enabled": True,
                    "path": str(root / "cache"),
                    "warn_size_gb": 1,
                    "stop_size_gb": 2,
                },
                logger=messages.append,
            )
            key = cache.cache_key(task, runtime)
            changed_runtime = replace(
                runtime,
                panel_config={"clip_limits": {"demo": 1.0}},
            )
            changed_key = cache.cache_key(task, changed_runtime)
            self.assertNotEqual(key, changed_key)
            embeddings = (
                torch.arange(8).reshape(2, 4).float(),
                torch.arange(8, 16).reshape(2, 4).float(),
                torch.arange(16, 24).reshape(2, 4).float(),
                torch.arange(24, 32).reshape(2, 4).float(),
            )
            sample_ids = [bag.sample_id for bag in task.bags]
            cache.save(key, sample_ids, embeddings)
            loaded = cache.load(key, sample_ids)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            for expected, actual in zip(embeddings, loaded):
                self.assertTrue(torch.equal(expected, actual))

    def test_zscore_stats_respect_selected_bags(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            embedding_path = root / "embeddings.npy"
            np.save(
                embedding_path,
                np.array(
                    [
                        [0.0, 0.0],
                        [1.0, 1.0],
                        [2.0, 2.0],
                        [3.0, 3.0],
                        [10.0, 10.0],
                        [11.0, 11.0],
                        [12.0, 12.0],
                        [13.0, 13.0],
                    ],
                    dtype=np.float32,
                ),
            )
            bags = tuple(
                BagRecord(
                    sample_id=f"sample-{index}",
                    dataset="demo",
                    split="train",
                    image_name=f"{index}.npy",
                    image_path=None,
                    patient_id=f"patient-{index}",
                    label=index % 2,
                    label_value=str(index % 2),
                    crops=(
                        CropRef(
                            coords0=(0, 0),
                            coords1=(1, 1),
                            embeddings_file=str(embedding_path),
                            embedding_idx=index * 2,
                        ),
                        CropRef(
                            coords0=(0, 1),
                            coords1=(1, 2),
                            embeddings_file=str(embedding_path),
                            embedding_idx=index * 2 + 1,
                        ),
                    ),
                )
                for index in range(4)
            )
            task = BenchmarkTask(
                dataset="demo",
                feature="Grade",
                class_names=("0", "1"),
                bags=bags,
                labels=np.array([0, 1, 0, 1]),
                patient_ids=(
                    "patient-0",
                    "patient-1",
                    "patient-2",
                    "patient-3",
                ),
            )
            fit_indices = np.array([2, 3])
            dataset = FrozenBagDataset(task, fit_indices)
            mean, std = compute_zscore_stats(
                dataset, np.arange(len(dataset))
            )
            expected_rows = torch.cat(
                [
                    dataset[index]["embeddings"]
                    for index in range(len(dataset))
                ],
                dim=0,
            ).numpy()
            self.assertTrue(
                np.allclose(mean, expected_rows.mean(axis=0))
            )
            self.assertTrue(
                np.allclose(std, expected_rows.std(axis=0))
            )

    def test_patient_bag_combines_patches_from_multiple_images(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            embedding_path = root / "embeddings.npy"
            np.save(
                embedding_path,
                np.arange(32, dtype=np.float32).reshape(16, 2),
            )
            rows = []
            for image_index in range(4):
                patient_index = image_index // 2
                label = "low" if patient_index == 0 else "high"
                for crop_index in range(2):
                    rows.append(
                        {
                            "dataset": "demo",
                            "feature": "Grade",
                            "patient": f"patient-{patient_index}",
                            "img_path": f"image-{image_index}.tiff",
                            "feature_value": label,
                            "coords0": f"(0, {crop_index * 2})",
                            "coords1": f"(2, {(crop_index + 1) * 2})",
                            "embeddings_file": str(embedding_path),
                            "embedding_idx": image_index * 2 + crop_index,
                        }
                    )

            frame = pd.DataFrame(rows)
            train_meta = root / "train.csv"
            test_meta = root / "test.csv"
            frame.iloc[:4].to_csv(train_meta, index=False)
            frame.iloc[4:].to_csv(test_meta, index=False)
            config = BenchmarkConfig(
                config_path=root / "config.yaml",
                checkpoint=root / "weights.pth",
                architecture_config=root / "architecture.yaml",
                train_meta=train_meta,
                test_meta=test_meta,
                output_dir=root / "results",
                datasets=("demo",),
                features=("Grade",),
                min_class_fraction=0.0,
                crop_size=(2, 2),
            )

            task = load_tasks(config)[0]
            self.assertEqual(len(task.bags), 2)
            self.assertEqual(task.patient_ids, ("patient-0", "patient-1"))
            self.assertEqual([len(bag.crops) for bag in task.bags], [4, 4])
            for train_indices, evaluation_indices in task.folds(2, 42):
                train_patients = {
                    task.patient_ids[index] for index in train_indices
                }
                evaluation_patients = {
                    task.patient_ids[index] for index in evaluation_indices
                }
                self.assertTrue(train_patients.isdisjoint(evaluation_patients))

    def test_source_patient_bag_loads_crops_from_each_image(self) -> None:
        bag = BagRecord(
            sample_id="demo:patient:p1",
            dataset="demo",
            split="train",
            image_name="p1",
            image_path=None,
            patient_id="p1",
            label=0,
            label_value="low",
            crops=(
                CropRef(
                    coords0=(0, 0),
                    coords1=(1, 1),
                    image_name="image-a",
                    split="train",
                ),
                CropRef(
                    coords0=(1, 1),
                    coords1=(2, 2),
                    image_name="image-b",
                    split="train",
                ),
            ),
        )
        task = BenchmarkTask(
            dataset="demo",
            feature="Grade",
            class_names=("high", "low"),
            bags=(bag,),
            labels=np.array([0]),
            patient_ids=("p1",),
        )

        class FakeStore:
            @staticmethod
            def get(image_name: str, split: str):
                del split
                value = 1.0 if image_name == "image-a" else 2.0
                return torch.full((1, 2, 2), value), torch.tensor([0])

        dataset = ImageBagDataset(task, FakeStore())  # type: ignore[arg-type]
        item = dataset[0]
        crops = item["crops"]
        assert isinstance(crops, torch.Tensor)
        self.assertEqual(crops.shape, (2, 1, 1, 1))
        self.assertEqual(crops[0].item(), 1.0)
        self.assertEqual(crops[1].item(), 2.0)

    def test_foundation_adapter_runtime_is_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            spec = FoundationModelSpec(
                adapter=(
                    "clinical_benchmark.foundation_models.dummy:"
                    "DummyFoundationAdapter"
                ),
                options={
                    "image_roots": {
                        "train": str(root / "train"),
                        "test": str(root / "test"),
                    }
                },
            )
            config = BenchmarkConfig(
                config_path=root / "benchmark.yaml",
                checkpoint=None,
                architecture_config=None,
                train_meta=root / "train.csv",
                test_meta=root / "test.csv",
                output_dir=root / "results",
                datasets=("demo",),
                features=("Grade",),
                foundation_model=spec,
            )
            runtime = load_runtime_config(config)
            self.assertIsInstance(runtime.adapter, DummyFoundationAdapter)
            self.assertEqual(
                runtime.options["image_roots"]["train"],
                str(root / "train"),
            )
            self.assertEqual(
                runtime.options["image_roots"]["test"],
                str(root / "test"),
            )

            with self.assertRaisesRegex(ValueError, "num_folds"):
                replace(config, num_folds=1)
            with self.assertRaisesRegex(ValueError, "batch_size"):
                replace(config, batch_size=0)
            with self.assertRaisesRegex(ValueError, "encoder_batch_size"):
                replace(config, encoder_batch_size=0)


class ClinicalBenchmarkCliTests(unittest.TestCase):
    def test_redaction_preserves_non_secret_tokenizer_path(self) -> None:
        redacted = redact_secrets(
            {
                "tokenizer_config": "/data/tokenizer.yaml",
                "api_key": "secret-value",
                "access_token": "secret-token",
            }
        )
        self.assertEqual(
            redacted["tokenizer_config"],
            "/data/tokenizer.yaml",
        )
        self.assertEqual(redacted["api_key"], "<redacted>")
        self.assertEqual(redacted["access_token"], "<redacted>")

    def test_required_comet_initialization_failure_raises(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config = BenchmarkConfig(
                config_path=root / "config.yaml",
                checkpoint=root / "weights.pth",
                architecture_config=root / "architecture.yaml",
                train_meta=root / "train.csv",
                test_meta=root / "test.csv",
                output_dir=root / "results",
                datasets=("demo",),
                features=("Grade",),
                comet={
                    "enabled": True,
                    "required": True,
                    "project_name": None,
                },
            )
            with self.assertRaisesRegex(
                RuntimeError,
                "Required Comet initialization failed",
            ):
                CometTracker(config, "finetune", root / "results", {})

    def test_comet_epoch_is_logged_immediately(self) -> None:
        tracker = CometTracker.__new__(CometTracker)
        tracker.experiment = Mock()
        tracker._warnings = set()
        tracker.log_epoch(
            "danenberg",
            "Grade",
            2,
            {
                "epoch": 3.0,
                "train_loss": 0.75,
                "monitor_loss": 0.8,
                "encoder_frozen": 0.0,
                "epoch_seconds": 12.5,
            },
        )
        tracker.experiment.log_metrics.assert_called_once_with(
            {
                "train_loss": 0.75,
                "monitor_loss": 0.8,
                "encoder_frozen": 0.0,
                "epoch_seconds": 12.5,
            },
            step=3,
            prefix="danenberg/Grade/fold_2/epoch/",
        )

    def test_all_config_overrides_map_to_config_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config = BenchmarkConfig(
                config_path=root / "config.yaml",
                checkpoint=root / "weights.pth",
                architecture_config=root / "architecture.yaml",
                train_meta=root / "train.csv",
                test_meta=root / "test.csv",
                output_dir=root / "results",
                datasets=("original",),
                features=("Original",),
            )
            captured: dict[str, BenchmarkConfig] = {}

            def capture_tasks(updated: BenchmarkConfig) -> list[BenchmarkTask]:
                captured["config"] = updated
                return []

            argv = [
                "clinical_benchmark",
                "--config",
                "ignored.yaml",
                "--dataset",
                "demo",
                "--feature",
                "Grade",
                "--output-dir",
                str(root / "override"),
                "--head",
                "logistic_regression",
                "--patient-column",
                "subject_id",
                "--no-require-patient-grouping",
                "--crop-size",
                "64",
                "64",
                "--no-enforce-crop-size",
                "--normalization",
                "none",
                "--device",
                "cpu",
                "--frozen-source",
                "live",
                "--head-lr",
                "0.1",
                "--encoder-lr",
                "0.2",
                "--freeze-encoder-epochs",
                "3",
                "--precision",
                "fp32",
                "--encoder-optimizer",
                "adamw",
                "--no-gradient-checkpointing",
                "--no-comet",
                "--comet-project",
                "audit",
                "--epochs",
                "7",
                "--patience",
                "8",
                "--num-folds",
                "2",
                "--fold-limit",
                "1",
                "--batch-size",
                "3",
                "--encoder-batch-size",
                "4",
                "--marker-batch-size",
                "2",
                "--seed",
                "5",
                "--num-workers",
                "2",
                "--inner-val-fraction",
                "0.2",
                "--max-crops-per-image",
                "6",
                "--dry-run",
            ]
            with patch.object(
                benchmark_cli.BenchmarkConfig,
                "load",
                return_value=config,
            ), patch.object(
                benchmark_cli,
                "load_tasks",
                side_effect=capture_tasks,
            ), patch.object(sys, "argv", argv):
                with self.assertRaises(SystemExit):
                    benchmark_cli.main()

            updated = captured["config"]
            self.assertEqual(updated.datasets, ("demo",))
            self.assertEqual(updated.features, ("Grade",))
            self.assertEqual(updated.head_type, "logistic_regression")
            self.assertEqual(updated.patient_column, "subject_id")
            self.assertFalse(updated.require_patient_grouping)
            self.assertEqual(updated.crop_size, (64, 64))
            self.assertFalse(updated.enforce_crop_size)
            self.assertEqual(updated.num_epochs, 7)
            self.assertEqual(updated.device, "cpu")
            self.assertEqual(updated.fold_limit, 1)
            self.assertEqual(updated.num_workers, 2)
            self.assertEqual(updated.marker_batch_size, 2)
            self.assertEqual(updated.max_crops_per_image, 6)
            self.assertFalse(updated.comet["enabled"])
            self.assertEqual(updated.comet["project_name"], "audit")


class ClinicalBenchmarkModelTests(unittest.TestCase):
    def test_linear_head_handles_padded_bags(self) -> None:
        head = MeanPoolLinearHead(input_dim=8, num_classes=2)
        embeddings = torch.randn(3, 5, 8)
        mask = torch.tensor(
            [
                [False, False, False, False, False],
                [False, False, False, True, True],
                [False, False, True, True, True],
            ]
        )
        logits, pooled = head(embeddings, mask)
        self.assertEqual(logits.shape, (3, 1))
        self.assertEqual(pooled.shape, (3, 8))

    def test_nonfinite_training_loss_is_rejected(self) -> None:
        self.assertEqual(_finite_loss_value(torch.tensor(1.25)), 1.25)
        with self.assertRaisesRegex(FloatingPointError, "Non-finite"):
            _finite_loss_value(torch.tensor(float("nan")))
        with self.assertRaisesRegex(FloatingPointError, "Non-finite"):
            _finite_loss_value(torch.tensor(float("inf")))

    def test_paper_abmil_head_matches_expected_shapes(self) -> None:
        head = PaperGatedABMILHead(
            input_dim=8,
            num_classes=3,
            hidden_dim=16,
            num_heads=4,
        )
        embeddings = torch.randn(2, 7, 8)
        mask = torch.zeros(2, 7, dtype=torch.bool)
        mask[1, 4:] = True
        logits, pooled = head(embeddings, mask)
        self.assertEqual(logits.shape, (2, 3))
        self.assertEqual(pooled.shape, (2, 32))
        attention = head.attention_weights(embeddings, mask)
        self.assertEqual(attention.shape, (2, 4, 7))

    def test_paper_abmil_head_masks_in_float16(self) -> None:
        head = PaperGatedABMILHead(
            input_dim=8,
            num_classes=2,
            hidden_dim=16,
            num_heads=4,
        ).half()
        embeddings = torch.randn(2, 7, 8, dtype=torch.float16)
        mask = torch.zeros(2, 7, dtype=torch.bool)
        mask[1, 4:] = True
        logits, pooled = head(embeddings, mask)
        self.assertEqual(logits.shape, (2, 1))
        self.assertEqual(pooled.shape, (2, 32))
        self.assertTrue(torch.isfinite(logits).all())

    def test_metrics_accept_paper_binary_logit_shape(self) -> None:
        metrics = compute_metrics(
            labels=np.array([0, 1, 0, 1]),
            logits=np.array([[-2.0], [2.0], [-1.0], [1.0]]),
            num_classes=2,
        )
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["macro_f1"], 1.0)
        self.assertEqual(metrics["auc"], 1.0)

    def test_multiclass_logreg_probabilities_round_trip(self) -> None:
        from sklearn.linear_model import LogisticRegression

        rng = np.random.default_rng(3)
        features = rng.normal(size=(30, 5))
        labels = np.arange(30) % 3
        classifier = LogisticRegression(max_iter=1000).fit(features, labels)
        probabilities = _logreg_probabilities(classifier, features, 3)
        logits = _probabilities_to_logits(probabilities, 3)
        recovered = np.exp(logits - logits.max(axis=1, keepdims=True))
        recovered /= recovered.sum(axis=1, keepdims=True)
        self.assertTrue(np.allclose(probabilities, recovered))

    def test_paired_delta_statistics(self) -> None:
        stats = _paired_delta_statistics(
            np.array([0.1, 0.2, 0.15, 0.05, 0.1]),
            seed=42,
        )
        self.assertGreater(stats["delta_mean"], 0)
        self.assertLessEqual(
            stats["delta_ci95_low"], stats["delta_ci95_high"]
        )
        self.assertEqual(stats["finetune_wins"], 5)

    def test_frozen_engine_runs_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            embedding_path = root / "embeddings.npy"
            rng = np.random.default_rng(7)
            np.save(embedding_path, rng.normal(size=(32, 8)).astype(np.float32))

            rows = []
            labels = tuple(
                "low" if image_index % 2 == 0 else "high"
                for image_index in range(8)
            )
            for image_index, label in enumerate(labels):
                for crop_index in range(2):
                    rows.append(
                        {
                            "dataset": "demo",
                            "feature": "Grade",
                            "img_path": f"{image_index}.npy",
                            "patient": f"patient-{image_index}",
                            "feature_value": label,
                            "coords0": f"(0, {crop_index * 8})",
                            "coords1": f"(8, {(crop_index + 1) * 8})",
                            "embeddings_file": str(embedding_path),
                            "embedding_idx": image_index * 2 + crop_index,
                        }
                    )

            frame = pd.DataFrame(rows)
            train_meta = root / "train.csv"
            test_meta = root / "test.csv"
            frame.iloc[:16].to_csv(train_meta, index=False)
            frame.iloc[16:].to_csv(test_meta, index=False)

            config = BenchmarkConfig(
                config_path=root / "config.yaml",
                checkpoint=root / "weights.pth",
                architecture_config=root / "architecture.yaml",
                train_meta=train_meta,
                test_meta=test_meta,
                output_dir=root / "results",
                datasets=("demo",),
                features=("Grade",),
                min_class_fraction=0.0,
                device="cpu",
                num_folds=2,
                num_epochs=2,
                patience=1,
                normalization="none",
                head_hidden_dim=8,
                head_num_heads=2,
                crop_size=(8, 8),
            )
            task = load_tasks(config)[0]
            fold_metrics = run_benchmark(config, [task], "frozen")
            self.assertEqual(len(fold_metrics), 2)
            self.assertTrue(
                (root / "results/frozen/fold_metrics.csv").exists()
            )
            self.assertTrue(
                (
                    root
                    / "results/frozen/demo__Grade/oof_predictions.csv"
                ).exists()
            )
            summary = pd.read_csv(
                root / "results/frozen/demo__Grade/oof_summary.csv"
            )
            self.assertEqual(summary.loc[0, "n_patients"], 8)

            logreg_config = replace(
                config,
                head_type="logistic_regression",
                output_dir=root / "results_logreg",
            )
            logreg_metrics = run_benchmark(
                logreg_config, [task], "frozen"
            )
            self.assertEqual(len(logreg_metrics), 2)
            self.assertTrue(
                (
                    root
                    / "results_logreg/frozen/demo__Grade/oof_predictions.csv"
                ).exists()
            )

    def test_finetune_engine_runs_with_dummy_foundation_model(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            train_dir = root / "data/train/demo/imgs"
            test_dir = root / "data/test/demo/imgs"
            train_dir.mkdir(parents=True)
            test_dir.mkdir(parents=True)

            rng = np.random.default_rng(11)
            rows = []
            for split, target_dir in (("train", train_dir), ("test", test_dir)):
                for image_index in range(2):
                    image_name = f"{split}_{image_index}.npy"
                    np.save(
                        target_dir / image_name,
                        rng.normal(size=(2, 32, 32)).astype(np.float32),
                    )
                    label = "low" if image_index == 0 else "high"
                    for crop_index in range(2):
                        rows.append(
                            {
                                "dataset": "demo",
                                "feature": "Grade",
                                "img_path": image_name,
                                "patient": f"{split}-patient-{image_index}",
                                "feature_value": label,
                                "coords0": f"(0, {crop_index * 16})",
                                "coords1": f"(16, {(crop_index + 1) * 16})",
                                "embeddings_file": "",
                                "embedding_idx": -1,
                                "_split": split,
                            }
                        )

            metadata = pd.DataFrame(rows)
            train_meta = root / "train.csv"
            test_meta = root / "test.csv"
            metadata[metadata["_split"] == "train"].drop(
                columns="_split"
            ).to_csv(train_meta, index=False)
            metadata[metadata["_split"] == "test"].drop(
                columns="_split"
            ).to_csv(test_meta, index=False)

            spec = FoundationModelSpec(
                adapter=(
                    "clinical_benchmark.foundation_models.dummy:"
                    "DummyFoundationAdapter"
                ),
                embedding_dim=4,
                options={
                    "image_roots": {
                        "train": str(root / "data/train"),
                        "test": str(root / "data/test"),
                    },
                    "embedding_dim": 4,
                },
            )

            config = BenchmarkConfig(
                config_path=root / "config.yaml",
                checkpoint=None,
                architecture_config=None,
                train_meta=train_meta,
                test_meta=test_meta,
                output_dir=root / "results",
                datasets=("demo",),
                features=("Grade",),
                min_class_fraction=0.0,
                device="cpu",
                num_folds=2,
                batch_size=2,
                num_epochs=2,
                patience=1,
                normalization="none",
                head_hidden_dim=8,
                head_num_heads=2,
                freeze_encoder_epochs=1,
                crop_size=(16, 16),
                foundation_model=spec,
            )
            task = load_tasks(config)[0]
            fold_metrics = run_benchmark(config, [task], "finetune")
            self.assertEqual(len(fold_metrics), 2)
            self.assertTrue(
                (root / "results/finetune/fold_metrics.csv").exists()
            )
            history = pd.read_csv(
                root
                / "results/finetune/demo__Grade/fold_0_history.csv"
            )
            self.assertEqual(len(history), 2)
            run_log = (
                root / "results/finetune/run.log"
            ).read_text()
            self.assertIn("fold 0 epoch 1/2", run_log)

            live_frozen_config = replace(config, frozen_source="live")
            live_frozen_metrics = run_benchmark(
                live_frozen_config, [task], "frozen"
            )
            self.assertEqual(len(live_frozen_metrics), 2)
            self.assertTrue(
                (root / "results/frozen/fold_metrics.csv").exists()
            )


if __name__ == "__main__":
    unittest.main()
