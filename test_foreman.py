import argparse
import csv
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tra_model import TRAAdapter, tra_losses
from foreman_pipeline import (
    ImageRecord,
    ObjectAnn,
    attention_guided_cutmix,
    generate_augmented_train,
    make_fewshot_split,
    mild_geometry,
    polygon_copy_paste,
    write_image,
)
from run_foreman_matrix import _write_aggregate
from train_tra import (
    CorruptionDataset,
    DetectorFeatureTeacher,
    IdentityDataset,
    _adapt_bgr_image_with_diagnostics,
    _checkpoint,
    _is_better_checkpoint,
    _letterbox_image,
    _should_adapt_train_image,
    export_adapted,
    detector_feature_consistency,
)


def _detector_training_complete(run_dir: Path, weights: Path, expected_epochs: int) -> bool:
    results_path = run_dir / "results.csv"
    if not weights.is_file() or weights.stat().st_size == 0 or not results_path.is_file():
        return False
    try:
        with results_path.open(newline="", encoding="utf-8-sig") as handle:
            epochs = [int(float(row["epoch"])) for row in csv.DictReader(handle) if row.get("epoch")]
    except (KeyError, TypeError, ValueError, OSError):
        return False
    return bool(epochs) and max(epochs) + 1 >= expected_epochs


class FOREMANRegressionTests(unittest.TestCase):
    def test_completed_detector_run_survives_teardown_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            weights = run_dir / "weights" / "best.pt"
            weights.parent.mkdir(parents=True)
            weights.write_bytes(b"checkpoint")
            with (run_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["epoch", "metric"])
                writer.writeheader()
                writer.writerows({"epoch": epoch, "metric": 0.1} for epoch in range(150))

            self.assertTrue(_detector_training_complete(run_dir, weights, 150))
            self.assertFalse(_detector_training_complete(run_dir, weights, 151))

    def test_residual_scale_attenuates_exported_correction(self):
        class FixedResidual(torch.nn.Module):
            def forward(self, image, _teacher):
                adapted = (image + 0.20).clamp(0.0, 1.0)
                spatial = image.shape[-2:]
                aux = {
                    "gate": torch.ones((image.shape[0], 1, *spatial), device=image.device),
                    "gate_evidence": torch.ones((image.shape[0], 1, *spatial), device=image.device),
                }
                return adapted, aux

        image = np.full((16, 16, 3), 100, dtype=np.uint8)
        full, full_diagnostics = _adapt_bgr_image_with_diagnostics(
            FixedResidual(), image, 16, torch.device("cpu"), residual_scale=1.0
        )
        half, half_diagnostics = _adapt_bgr_image_with_diagnostics(
            FixedResidual(), image, 16, torch.device("cpu"), residual_scale=0.5
        )

        full_delta = float(np.abs(full.astype(np.float32) - image).mean())
        half_delta = float(np.abs(half.astype(np.float32) - image).mean())
        self.assertAlmostEqual(half_delta / full_delta, 0.5, delta=0.03)
        self.assertAlmostEqual(
            half_diagnostics["residual_l1"] / full_diagnostics["residual_l1"],
            0.5,
            places=5,
        )

    def test_letterbox_preserves_aspect_ratio(self):
        image = np.zeros((40, 80, 3), dtype=np.uint8)
        boxed, (top, left, new_h, new_w) = _letterbox_image(image, 64)

        self.assertEqual(boxed.shape, (64, 64, 3))
        self.assertEqual((new_h, new_w), (32, 64))
        self.assertEqual((top, left), (16, 0))

    def test_corruption_changes_by_epoch_and_applies_holes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = np.full((40, 80, 3), 128, dtype=np.uint8)
            image[12:28, 30:50] = (30, 180, 240)
            write_image(root / "train" / "images" / "sample.jpg", image)
            label = root / "train" / "labels" / "sample.txt"
            label.parent.mkdir(parents=True)
            label.write_text("0 0.5 0.5 0.25 0.4\n", encoding="utf-8")

            data = CorruptionDataset(root, size=64, seed=7)
            degraded0, clean0, masks0 = data[0]
            data.set_epoch(1)
            degraded1, _, masks1 = data[0]

            self.assertFalse(torch.equal(degraded0, degraded1))
            self.assertGreater(float(masks0[2].sum()), 0.0)
            self.assertGreater(float(masks1[2].sum()), 0.0)
            hole = masks0[2] > 0.5
            self.assertGreater(float((degraded0[:, hole] - clean0[:, hole]).abs().mean()), 0.05)

    def test_target_pixels_can_be_enhanced_but_not_inpainted(self):
        torch.manual_seed(3)
        model = TRAAdapter(base=4)
        image = torch.rand(1, 3, 32, 32)
        masks = torch.zeros(1, 3, 32, 32)
        masks[:, 0, 8:24, 8:24] = 1.0
        masks[:, 1, 8:24, 8:24] = 1.0
        masks[:, 2, 0:6, 0:6] = 1.0

        adapted, aux = model(image, masks, teacher_ratio=1.0)
        prior = aux["prior"]

        self.assertEqual(adapted.shape, image.shape)
        self.assertTrue(torch.allclose(prior.sum(dim=1), torch.ones_like(prior[:, 0]), atol=2e-5))
        self.assertGreater(float(prior[:, 1, 12:20, 12:20].mean()), 0.9)
        self.assertLess(float(prior[:, 2, 12:20, 12:20].max()), 1e-5)

        losses = tra_losses(adapted, image, image, masks, aux)
        self.assertTrue(all(torch.isfinite(value) for value in losses.values()))
        self.assertLess(float(losses["route"]), 10.0)

    def test_zero_degradation_mask_strictly_bypasses_adapter(self):
        torch.manual_seed(4)
        model = TRAAdapter(base=4, bypass_threshold=0.10)
        image = torch.rand(1, 3, 32, 32)
        masks = torch.zeros(1, 3, 32, 32)

        adapted, aux = model(image, masks, teacher_ratio=1.0)

        self.assertTrue(torch.equal(adapted, image))
        self.assertEqual(int(torch.count_nonzero(aux["gate"])), 0)

    def test_identity_dataset_excludes_synthetic_degradation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = np.full((16, 16, 3), 128, dtype=np.uint8)
            for name in ["original.jpg", "degraded.jpg", "cutmix.jpg"]:
                write_image(root / "train" / "images" / name, image)
                label = root / "train" / "labels" / f"{Path(name).stem}.txt"
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
            manifest = {
                "version": 1,
                "generated": [
                    {"name": "degraded.jpg", "mode": "degrade"},
                    {"name": "cutmix.jpg", "mode": "cutmix"},
                ],
            }
            (root / "augmentation_manifest.json").write_text(
                json.dumps(manifest),
                encoding="utf-8",
            )

            dataset = IdentityDataset(root, size=16)

            self.assertEqual([path.name for path in dataset.items], ["cutmix.jpg", "original.jpg"])
            self.assertEqual(dataset.excluded_degraded, 1)
            _, identity_masks = dataset[0]
            self.assertEqual(tuple(identity_masks.shape), (3, 16, 16))
            self.assertGreater(float(identity_masks[0].sum()), 0.0)
            self.assertEqual(int(torch.count_nonzero(identity_masks[1:])), 0)

    def test_identity_dataset_excludes_validation_source_and_derived_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = np.full((16, 16, 3), 128, dtype=np.uint8)
            for name in ["heldout.jpg", "train.jpg", "derived.jpg"]:
                write_image(root / "train" / "images" / name, image)
                label = root / "train" / "labels" / f"{Path(name).stem}.txt"
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
            (root / "augmentation_manifest.json").write_text(
                json.dumps(
                    {
                        "generated": [
                            {"name": "derived.jpg", "source": "heldout.jpg", "mode": "copy_paste"}
                        ]
                    }
                ),
                encoding="utf-8",
            )

            dataset = IdentityDataset(root, size=16, excluded_sources=["heldout.jpg"])

            self.assertEqual([path.name for path in dataset.items], ["train.jpg"])
            self.assertEqual(dataset.excluded_validation_sources, 2)

    def test_identity_object_channel_is_not_supervised_as_background(self):
        torch.manual_seed(8)
        model = TRAAdapter(base=4)
        image = torch.rand(1, 3, 32, 32)
        masks = torch.zeros(1, 3, 32, 32)
        masks[:, 0, 8:24, 8:24] = 1.0

        adapted, aux = model(image, None)
        losses = tra_losses(
            adapted,
            image,
            image,
            masks,
            aux,
            identity_adapted=adapted,
            identity_target=image,
            identity_aux=aux,
            identity_masks=masks,
        )

        expected = torch.nn.functional.binary_cross_entropy(aux["mask_pred"], masks)
        self.assertTrue(torch.allclose(losses["identity_mask"], expected))

    def test_detector_feature_consistency_backpropagates_to_adapted_image_features(self):
        torch.manual_seed(12)
        clean = [torch.rand(1, 8, 8, 8), torch.rand(1, 16, 4, 4)]
        identical = [feature.clone().requires_grad_(True) for feature in clean]
        object_mask = torch.zeros(1, 1, 16, 16)
        object_mask[:, :, 4:12, 4:12] = 1.0

        zero_loss = detector_feature_consistency(identical, clean, object_mask)
        self.assertLess(float(zero_loss), 1e-6)

        changed = [torch.flip(feature, dims=[1]).detach().requires_grad_(True) for feature in clean]
        feature_loss = detector_feature_consistency(changed, clean, object_mask)
        feature_loss.backward()

        self.assertGreater(float(feature_loss), 0.0)
        self.assertTrue(all(feature.grad is not None for feature in changed))
        self.assertTrue(all(torch.isfinite(feature.grad).all() for feature in changed))

        scaled = [(feature * 2).detach().requires_grad_(True) for feature in clean]
        magnitude_loss = detector_feature_consistency(scaled, clean, object_mask)
        self.assertGreater(float(magnitude_loss), 0.0)

    def test_frozen_detector_teacher_preserves_gradient_to_adapter_input(self):
        try:
            from ultralytics import YOLO
        except Exception:
            self.skipTest("Ultralytics is unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "yolov8n_untrained.pt"
            YOLO("yolov8n.yaml").save(checkpoint)
            teacher = DetectorFeatureTeacher(checkpoint, torch.device("cpu"))
            clean = torch.rand(1, 3, 64, 64)
            adapted = clean.clone().requires_grad_(True)
            object_mask = torch.ones(1, 1, 64, 64)

            loss = teacher.loss(adapted, clean, object_mask)
            loss.backward()

            self.assertIsNotNone(adapted.grad)
            self.assertTrue(torch.isfinite(adapted.grad).all())
            self.assertTrue(all(parameter.grad is None for parameter in teacher.model.parameters()))

            supervised_input = clean.clone().requires_grad_(True)
            targets = {
                "batch_idx": torch.tensor([0.0]),
                "cls": torch.tensor([[0.0]]),
                "bboxes": torch.tensor([[0.5, 0.5, 0.4, 0.4]]),
            }
            detection_loss = teacher.supervised_loss(supervised_input, targets)
            detection_loss.backward()
            self.assertGreater(float(detection_loss), 0.0)
            self.assertIsNotNone(supervised_input.grad)
            self.assertTrue(torch.isfinite(supervised_input.grad).all())
            self.assertTrue(all(parameter.grad is None for parameter in teacher.model.parameters()))

    def test_parallel_export_only_adapts_degradation_branch(self):
        self.assertTrue(_should_adapt_train_image("degrade"))
        self.assertFalse(_should_adapt_train_image("cutmix"))
        self.assertFalse(_should_adapt_train_image("copy_paste"))
        self.assertFalse(_should_adapt_train_image("mild_geometry"))
        self.assertFalse(_should_adapt_train_image(None))

    def test_export_keeps_raw_evaluation_images_and_records_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = np.full((16, 20, 3), 128, dtype=np.uint8)
            for split in ("train", "val", "test"):
                write_image(root / split / "images" / "source.jpg", image)
                label = root / split / "labels" / "source.txt"
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
            write_image(root / "train" / "images" / "degradation_source.jpg", image)
            label = root / "train" / "labels" / "degradation_source.txt"
            label.write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
            (root / "split.json").write_text(
                json.dumps({"train": ["source.jpg"], "val": ["source.jpg"], "test": ["source.jpg"]}),
                encoding="utf-8",
            )
            (root / "augmentation_manifest.json").write_text(
                json.dumps(
                    {
                        "generated": [
                            {
                                "name": "degradation_source.jpg",
                                "source": "source.jpg",
                                "branch": "degradation",
                                "mode": "degrade",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            model = TRAAdapter(base=4, bypass_threshold=0.10)
            checkpoint = root / "gia.pt"
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": {"base": 4, "bypass_threshold": 0.10, "format_version": 7},
                },
                checkpoint,
            )
            out = root / "exported"
            export_adapted(
                argparse.Namespace(
                    dataset=str(root),
                    checkpoint=str(checkpoint),
                    out=str(out),
                    size=16,
                    seed=42,
                    bypass_threshold=0.30,
                    adapt_eval=False,
                    device="cpu",
                )
            )
            self.assertEqual(
                (out / "val" / "images" / "source.jpg").read_bytes(),
                (root / "val" / "images" / "source.jpg").read_bytes(),
            )
            self.assertEqual(
                (out / "test" / "images" / "source.jpg").read_bytes(),
                (root / "test" / "images" / "source.jpg").read_bytes(),
            )
            manifest = json.loads((out / "adaptation_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["evaluation_policy"], "raw_original")
            self.assertFalse(manifest["real_paired_supervision"])
            self.assertAlmostEqual(manifest["export_bypass_threshold"], 0.30)

    def test_mild_geometry_updates_and_clips_labels(self):
        image = np.full((80, 120, 3), 128, dtype=np.uint8)
        anns = [ObjectAnn(0, (30.0, 20.0, 40.0, 30.0))]

        transformed, transformed_anns = mild_geometry(image, anns, random.Random(17))

        self.assertEqual(transformed.shape, image.shape)
        self.assertEqual(len(transformed_anns), 1)
        x, y, width, height = transformed_anns[0].bbox
        self.assertGreaterEqual(x, 0.0)
        self.assertGreaterEqual(y, 0.0)
        self.assertLessEqual(x + width, image.shape[1])
        self.assertLessEqual(y + height, image.shape[0])

    def test_paired_views_create_original_structural_and_degradation_branches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            base = root / "run" / "base"
            image = np.full((32, 48, 3), 128, dtype=np.uint8)
            write_image(source / "images" / "sample.jpg", image)
            record = ImageRecord("sample.jpg", 48, 32, [ObjectAnn(0, (12.0, 8.0, 20.0, 16.0))])
            for split in ("train", "val", "test"):
                write_image(base / split / "images" / "sample.jpg", image)
                label = base / split / "labels" / "sample.txt"
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text("0 0.458333 0.500000 0.416667 0.500000\n", encoding="utf-8")
            (base / "split.json").write_text(
                json.dumps({"train": ["sample.jpg"], "val": ["sample.jpg"], "test": ["sample.jpg"]}),
                encoding="utf-8",
            )

            augmented = generate_augmented_train(base, source, {"sample.jpg": record}, repeats=1, seed=9)
            manifest = json.loads((augmented / "augmentation_manifest.json").read_text(encoding="utf-8"))

            self.assertEqual(len(list((augmented / "train" / "images").glob("*.jpg"))), 3)
            self.assertEqual({item["branch"] for item in manifest["generated"]}, {"structural", "degradation"})
            self.assertNotIn("cutmix", {item["mode"] for item in manifest["generated"]})
            self.assertNotIn("mixup", {item["mode"] for item in manifest["generated"]})

    def test_cutmix_skips_when_receiver_label_would_be_hidden(self):
        image = np.full((64, 64, 3), 80, dtype=np.uint8)
        donor = np.full((64, 64, 3), 200, dtype=np.uint8)
        receiver_anns = [ObjectAnn(0, (0.0, 0.0, 64.0, 64.0))]
        donor_anns = [ObjectAnn(1, (8.0, 8.0, 16.0, 16.0))]

        augmented, augmented_anns = attention_guided_cutmix(
            image,
            receiver_anns,
            donor,
            donor_anns,
            random.Random(9),
        )

        self.assertTrue(np.array_equal(augmented, image))
        self.assertEqual(augmented_anns, receiver_anns)

    def test_copy_paste_skips_when_receiver_label_would_be_hidden(self):
        image = np.full((64, 64, 3), 80, dtype=np.uint8)
        donor = np.full((64, 64, 3), 200, dtype=np.uint8)
        receiver_anns = [ObjectAnn(0, (0.0, 0.0, 64.0, 64.0))]
        donor_anns = [ObjectAnn(1, (8.0, 8.0, 24.0, 24.0))]

        augmented, augmented_anns = polygon_copy_paste(
            image,
            receiver_anns,
            donor,
            donor_anns,
            random.Random(11),
        )

        self.assertTrue(np.array_equal(augmented, image))
        self.assertEqual(augmented_anns, receiver_anns)

    def test_evaluation_split_is_fixed_across_training_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "source"
            images = []
            annotations = []
            for index in range(20):
                name = f"sample_{index:02d}.jpg"
                write_image(root / "images" / name, np.full((12, 12, 3), index, dtype=np.uint8))
                images.append({"id": index, "file_name": name, "width": 12, "height": 12})
                annotations.append(
                    {"id": index, "image_id": index, "category_id": 0, "bbox": [2, 2, 6, 6]}
                )
            (root / "extcon_gt.json").write_text(
                json.dumps({"images": images, "annotations": annotations}),
                encoding="utf-8",
            )

            split_a = make_fewshot_split(root, Path(tmp) / "a", shots=1, seed=42, split_seed=2026)
            split_b = make_fewshot_split(root, Path(tmp) / "b", shots=1, seed=3407, split_seed=2026)

            self.assertEqual(split_a["val"], split_b["val"])
            self.assertEqual(split_a["test"], split_b["test"])

    def test_checkpoint_does_not_serialize_argparse_callback(self):
        model = TRAAdapter(base=4)
        args = argparse.Namespace(base=4, func=lambda _: None, size=64)
        checkpoint = _checkpoint(model, args, epoch=2, step=100, val_loss=0.5, detector_map=0.25)

        self.assertNotIn("func", checkpoint["config"])
        self.assertEqual(checkpoint["config"]["format_version"], 7)
        self.assertEqual(checkpoint["step"], 100)
        self.assertEqual(checkpoint["detector_map50_95"], 0.25)

    def test_checkpoint_selection_prioritizes_detector_map(self):
        self.assertTrue(
            _is_better_checkpoint(
                0.31, 2.0, 0.30, 0.1, 1e-5, 1e-4, "adapted_detector_map"
            )
        )
        self.assertFalse(
            _is_better_checkpoint(
                0.29, 0.01, 0.30, 1.0, 1e-5, 1e-4, "adapted_detector_map"
            )
        )
        self.assertTrue(
            _is_better_checkpoint(
                0.30, 0.8, 0.30, 1.0, 1e-5, 1e-4, "adapted_detector_map"
            )
        )

    def test_checkpoint_selection_can_use_synthetic_validation_loss(self):
        self.assertTrue(_is_better_checkpoint(float("nan"), 0.8, float("nan"), 1.0, 1e-5, 1e-4))
        self.assertFalse(_is_better_checkpoint(float("nan"), 1.1, float("nan"), 1.0, 1e-5, 1e-4))

    def test_aggregate_reports_paired_delta_and_confidence_interval(self):
        rows = []
        values_by_seed = [
            (42, {"baseline": 0.10, "augmented": 0.115, "foreman": 0.12}),
            (123, {"baseline": 0.15, "augmented": 0.15, "foreman": 0.16}),
        ]
        for seed, values in values_by_seed:
            for variant, value in values.items():
                rows.append(
                    {
                        "seed": seed,
                        "shots": 5,
                        "variant": variant,
                        "status": "ok",
                        "precision": value,
                        "recall": value,
                        "mAP50": value,
                        "mAP50_95": value,
                    }
                )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "aggregate.json"
            _write_aggregate(path, rows)
            with path.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as handle:
                aggregate = list(csv.DictReader(handle))

        foreman_row = next(row for row in aggregate if row["variant"] == "foreman")
        self.assertEqual(foreman_row["paired_n"], "2")
        self.assertAlmostEqual(float(foreman_row["mAP50_95_delta_vs_baseline_mean"]), 0.015)
        self.assertEqual(foreman_row["paired_n_vs_augmented"], "2")
        self.assertAlmostEqual(float(foreman_row["mAP50_95_delta_vs_augmented_mean"]), 0.0075)
        self.assertLess(
            float(foreman_row["mAP50_95_delta_ci95_low"]),
            float(foreman_row["mAP50_95_delta_ci95_high"]),
        )


if __name__ == "__main__":
    unittest.main()
