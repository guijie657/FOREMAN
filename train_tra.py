"""Pre-train and export the Teacher-Routed Adapter used by FOREMAN."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from tra_model import TRAAdapter, PatchDiscriminator, tra_losses
from foreman_pipeline import (
    CLASS_NAMES,
    EXTCON_DEGRADATION_MODES,
    EXTCON_DEGRADATION_SEVERITY,
    apply_degradation,
    read_image,
    read_yolo_label,
    object_attention,
    write_data_yaml,
    write_image,
)


def _device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    requested = str(requested).lower()
    allow_cpu_fallback = requested == "auto"
    index = 0 if requested in {"auto", "cuda"} else int(requested.removeprefix("cuda:"))
    if torch.cuda.is_available():
        try:
            cuda_device = torch.device(f"cuda:{index}")
            x = torch.zeros(1, device=cuda_device)
            _ = x + 1
            return cuda_device
        except Exception as exc:
            print(f"[WARN] CUDA is visible but unusable ({exc}); falling back to CPU")
    if not allow_cpu_fallback:
        raise RuntimeError(
            f"CUDA device {index} was requested but is not usable. Install a CUDA-compatible "
            "PyTorch build or use --device cpu explicitly."
        )
    return torch.device("cpu")


def _letterbox_image(image: np.ndarray, size: int) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Resize without distorting aspect ratio and return content geometry."""
    if size < 16 or size % 4:
        raise ValueError("TRA size must be at least 16 and divisible by 4")
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
    left = (size - new_w) // 2
    right = size - new_w - left
    top = (size - new_h) // 2
    bottom = size - new_h - top
    # Match the detector's neutral letterbox border instead of reflecting
    # objects into the padded area.
    boxed = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    return boxed, (top, left, new_h, new_w)


def _letterbox_mask(mask: np.ndarray, size: int, geometry: Tuple[int, int, int, int]) -> np.ndarray:
    top, left, new_h, new_w = geometry
    out = np.zeros((size, size), dtype=np.float32)
    out[top : top + new_h, left : left + new_w] = cv2.resize(
        mask.astype(np.float32),
        (new_w, new_h),
        interpolation=cv2.INTER_LINEAR,
    )
    return out


class CorruptionDataset(Dataset):
    def __init__(
        self,
        dataset_root: Path,
        split: str = "train",
        size: int = 512,
        seed: int = 42,
        items: Optional[Sequence[Path]] = None,
        return_labels: bool = False,
    ):
        self.root, self.split, self.size, self.seed = Path(dataset_root), split, size, seed
        self.return_labels = bool(return_labels)
        self.epoch = 0
        self.items = list(items) if items is not None else sorted((self.root / split / "images").glob("*.jpg"))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        p = self.items[index]
        image = read_image(p)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        clean, geometry = _letterbox_image(image, self.size)
        rr = random.Random(self.seed + self.epoch * 1_000_003 + index * 104_729)
        # Match the ExtCon protocol exactly: five named extreme conditions.
        # ``extcon_gt.json`` has object labels, not a per-image condition label,
        # so this is a controlled synthetic pre-training distribution.
        mode = rr.choice(EXTCON_DEGRADATION_MODES)
        degraded = apply_degradation(clean, mode, rr.uniform(*EXTCON_DEGRADATION_SEVERITY), rr)
        # Object masks are generated from the available YOLO labels.  The
        # degradation and hole masks are synthetic training supervision.
        labels = read_yolo_label(self.root / self.split / "labels" / f"{p.stem}.txt", image.shape[1], image.shape[0])
        obj = object_attention(image.shape[0], image.shape[1], labels, dilation=max(3, image.shape[0] // 80))
        obj = _letterbox_mask(obj, self.size, geometry)
        difference = np.abs(degraded.astype(np.float32) - clean.astype(np.float32)).mean(axis=2) / 255.0
        deg = np.clip(cv2.GaussianBlur(difference, (0, 0), 3) / 0.20, 0, 1)
        # Irregular background hole mask, never inside the protected object area.
        hole = np.zeros((self.size, self.size), np.uint8)
        top, left, new_h, new_w = geometry
        for _ in range(rr.randint(1, 3)):
            cx, cy = rr.randrange(left, left + new_w), rr.randrange(top, top + new_h)
            ax, ay = rr.randrange(max(4, self.size // 16), max(5, self.size // 4)), rr.randrange(max(4, self.size // 16), max(5, self.size // 4))
            cv2.ellipse(hole, (cx, cy), (ax, ay), rr.randrange(180), 0, 360, 255, -1)
        valid = np.zeros((self.size, self.size), dtype=np.float32)
        valid[top : top + new_h, left : left + new_w] = 1.0
        hole = (hole.astype(np.float32) / 255.0) * (1.0 - (obj > 0.25).astype(np.float32)) * valid
        # The previous implementation supervised random holes that were absent
        # from the input. Apply them so the inpainting target is observable.
        fill = np.empty_like(degraded)
        fill[...] = np.asarray([rr.randrange(16, 240) for _ in range(3)], dtype=np.uint8)
        alpha = hole[..., None]
        degraded = np.uint8(np.clip(degraded * (1.0 - alpha) + fill * alpha, 0, 255))

        def to_tensor(a):
            return torch.from_numpy(a.transpose(2, 0, 1).copy()).float() / 255.0

        masks = torch.from_numpy(np.stack([obj, deg, hole], axis=0).copy()).float()
        sample = (to_tensor(degraded), to_tensor(clean), masks)
        if not self.return_labels:
            return sample
        top, left, new_h, new_w = geometry
        sx, sy = new_w / image.shape[1], new_h / image.shape[0]
        classes, boxes = [], []
        for ann in labels:
            x, y, bw, bh = ann.bbox
            xc = (left + (x + bw / 2.0) * sx) / self.size
            yc = (top + (y + bh / 2.0) * sy) / self.size
            nw, nh = bw * sx / self.size, bh * sy / self.size
            if nw > 0 and nh > 0:
                classes.append([float(ann.cls)])
                boxes.append([xc, yc, nw, nh])
        class_tensor = torch.tensor(classes, dtype=torch.float32).reshape(-1, 1)
        box_tensor = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        return *sample, class_tensor, box_tensor


def collate_corruption_batch(batch):
    degraded, clean, masks, classes, boxes = zip(*batch)
    batch_indices = [torch.full((len(cls),), index, dtype=torch.float32) for index, cls in enumerate(classes)]
    return (
        torch.stack(degraded),
        torch.stack(clean),
        torch.stack(masks),
        {
            "batch_idx": torch.cat(batch_indices) if batch_indices else torch.empty(0),
            "cls": torch.cat(classes) if classes else torch.empty((0, 1)),
            "bboxes": torch.cat(boxes) if boxes else torch.empty((0, 4)),
        },
    )


class IdentityDataset(Dataset):
    """Images whose appearance and label-aligned edges must be preserved."""

    def __init__(
        self,
        dataset_root: Path,
        split: str = "train",
        size: int = 512,
        excluded_sources: Optional[Sequence[str]] = None,
    ):
        dataset_root = Path(dataset_root)
        self.root = dataset_root
        self.split = split
        items = sorted((dataset_root / split / "images").glob("*.jpg"))
        degraded_names = set()
        derived_from_excluded = set()
        excluded_sources = {str(name) for name in (excluded_sources or [])}
        manifest_path = dataset_root / "augmentation_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            degraded_names = {
                str(item["name"])
                for item in manifest.get("generated", [])
                if item.get("mode") == "degrade" and item.get("name")
            }
            derived_from_excluded = {
                str(item["name"])
                for item in manifest.get("generated", [])
                if item.get("name") and str(item.get("source", "")) in excluded_sources
            }
        excluded_names = degraded_names | excluded_sources | derived_from_excluded
        self.items = [path for path in items if path.name not in excluded_names]
        self.excluded_degraded = sum(path.name in degraded_names for path in items)
        self.excluded_validation_sources = sum(
            path.name in excluded_sources or path.name in derived_from_excluded for path in items
        )
        self.size = size
        if not self.items:
            raise RuntimeError(f"No identity images found under {dataset_root / split / 'images'}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path = self.items[index]
        image = cv2.cvtColor(read_image(path), cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        boxed, geometry = _letterbox_image(image, self.size)
        labels = read_yolo_label(
            self.root / self.split / "labels" / f"{path.stem}.txt",
            width,
            height,
        )
        object_mask = object_attention(
            height,
            width,
            labels,
            dilation=max(3, min(height, width) // 80),
        )
        object_mask = _letterbox_mask(object_mask, self.size, geometry)
        identity_masks = torch.from_numpy(
            np.stack(
                [object_mask, np.zeros_like(object_mask), np.zeros_like(object_mask)],
                axis=0,
            ).copy()
        ).float()
        tensor = torch.from_numpy(boxed.transpose(2, 0, 1).copy()).float() / 255.0
        return tensor, identity_masks


def detector_feature_consistency(
    adapted_features: Sequence[torch.Tensor],
    clean_features: Sequence[torch.Tensor],
    object_mask: torch.Tensor,
    object_weight: float = 3.0,
    magnitude_weight: float = 0.25,
) -> torch.Tensor:
    """Preserve YOLO feature direction and magnitude after adaptation."""
    if len(adapted_features) != len(clean_features) or not adapted_features:
        raise ValueError("adapted_features and clean_features must have equal non-zero length")
    losses = []
    for adapted, clean in zip(adapted_features, clean_features):
        clean = clean.detach()
        adapted_norm = F.normalize(adapted.float(), dim=1, eps=1e-6)
        clean_norm = F.normalize(clean.float(), dim=1, eps=1e-6)
        cosine_distance = (1.0 - (adapted_norm * clean_norm).sum(dim=1, keepdim=True)).clamp_min(0.0)
        adapted_magnitude = adapted.float().square().mean(dim=1, keepdim=True).add(1e-6).sqrt()
        clean_magnitude = clean.float().square().mean(dim=1, keepdim=True).add(1e-6).sqrt()
        magnitude_distance = (adapted_magnitude - clean_magnitude).abs() / (clean_magnitude.detach() + 1e-3)
        distance = cosine_distance + float(magnitude_weight) * magnitude_distance.clamp_max(5.0)
        target = F.interpolate(object_mask.float(), size=distance.shape[-2:], mode="bilinear", align_corners=False)
        weights = 1.0 + float(object_weight) * target
        losses.append((distance * weights).sum() / (weights.sum() + 1e-6))
    return torch.stack(losses).mean()


class DetectorFeatureTeacher:
    """Frozen YOLO teacher using the feature pyramid entering its Detect head."""

    def __init__(
        self,
        checkpoint: Path,
        device: torch.device,
        object_weight: float = 3.0,
        magnitude_weight: float = 0.25,
    ) -> None:
        try:
            from ultralytics import YOLO
            from ultralytics.cfg import get_cfg
        except Exception as exc:
            raise RuntimeError("Ultralytics is required for detector-aware TRA training") from exc
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing detector teacher checkpoint: {checkpoint}")
        self.model = YOLO(str(checkpoint)).model.to(device).float().eval()
        if isinstance(self.model.args, dict):
            self.model.args = get_cfg(overrides=self.model.args)
        self.model.requires_grad_(False)
        self.object_weight = float(object_weight)
        self.magnitude_weight = float(magnitude_weight)
        self.detect_layer = next(
            (
                module
                for module in reversed(list(self.model.model))
                if "detect" in module.__class__.__name__.lower()
            ),
            None,
        )
        if self.detect_layer is None:
            raise ValueError("Could not locate the YOLO Detect head for feature supervision")
        # DetectionModel.loss needs the Detect head's training-output path.  In
        # eval mode Ultralytics decodes inference tensors, which cannot be used
        # for the gradient from the frozen teacher back into the TRA input.
        # Keep the rest of the teacher in eval mode and freeze all parameters.
        self.detect_layer.train()
        print(
            f"[TRA] detector feature source={self.detect_layer.__class__.__name__} "
            f"(automatic pre-hook)"
        )

    def _capture(self, image: torch.Tensor) -> List[torch.Tensor]:
        captured: List[torch.Tensor] = []

        def capture_inputs(_module, inputs) -> None:
            payload = inputs[0] if len(inputs) == 1 else inputs
            values = payload if isinstance(payload, (list, tuple)) else [payload]
            captured.extend(value for value in values if isinstance(value, torch.Tensor))

        handle = self.detect_layer.register_forward_pre_hook(capture_inputs)
        try:
            self.model(image)
        finally:
            handle.remove()
        if not captured:
            raise RuntimeError("YOLO Detect head did not receive feature tensors")
        return captured

    def loss(self, adapted: torch.Tensor, clean: torch.Tensor, object_mask: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            clean_features = [feature.detach() for feature in self._capture(clean)]
        adapted_features = self._capture(adapted)
        return detector_feature_consistency(
            adapted_features,
            clean_features,
            object_mask,
            object_weight=self.object_weight,
            magnitude_weight=self.magnitude_weight,
        )

    def supervised_loss(self, adapted: torch.Tensor, targets: dict) -> torch.Tensor:
        """Backpropagate YOLO label loss to TRA while detector weights stay frozen."""
        batch = {
            "img": adapted,
            "batch_idx": targets["batch_idx"].to(adapted.device),
            "cls": targets["cls"].to(adapted.device),
            "bboxes": targets["bboxes"].to(adapted.device),
        }
        loss_components, _ = self.model.loss(batch)
        return loss_components.sum() / max(1, adapted.shape[0])


@torch.inference_mode()
def _adapt_bgr_image_with_diagnostics(
    model: TRAAdapter,
    image: np.ndarray,
    size: int,
    device: torch.device,
    residual_scale: float = 1.0,
) -> Tuple[np.ndarray, dict]:
    """Apply the learned residual and report label-free routing diagnostics."""
    if not 0.0 <= residual_scale <= 1.0:
        raise ValueError("residual_scale must be in [0, 1]")
    h, w = image.shape[:2]
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    boxed, geometry = _letterbox_image(rgb, size)
    tensor = torch.from_numpy(boxed.transpose(2, 0, 1).copy()).float().div(255).unsqueeze(0).to(device)
    adapted, aux = model(tensor, None)
    adapted_np = adapted[0].permute(1, 2, 0).float().cpu().numpy()
    boxed_float = boxed.astype(np.float32) / 255.0
    top, left, new_h, new_w = geometry
    residual = (adapted_np - boxed_float)[top : top + new_h, left : left + new_w]
    residual = residual * residual_scale
    gate = aux["gate"][0, 0].float().cpu().numpy()[top : top + new_h, left : left + new_w]
    evidence = aux["gate_evidence"][0, 0].float().cpu().numpy()[top : top + new_h, left : left + new_w]
    diagnostics = {
        "active_pixel_fraction": float((gate > 1e-6).mean()),
        "gate_mean": float(gate.mean()),
        "gate_max": float(gate.max()),
        "evidence_mean": float(evidence.mean()),
        "residual_l1": float(np.abs(residual).mean()),
    }
    residual = cv2.resize(residual, (w, h), interpolation=cv2.INTER_LINEAR)
    output = np.uint8(np.clip(rgb.astype(np.float32) / 255.0 + residual, 0, 1) * 255.0)
    return cv2.cvtColor(output, cv2.COLOR_RGB2BGR), diagnostics


@torch.inference_mode()
def _adapt_bgr_image(
    model: TRAAdapter,
    image: np.ndarray,
    size: int,
    device: torch.device,
) -> np.ndarray:
    """Compatibility wrapper for validation code and existing callers."""
    return _adapt_bgr_image_with_diagnostics(model, image, size, device)[0]


class DetectorMAPValidator:
    """Select TRA checkpoints by detector mAP on the fixed validation split."""

    def __init__(self, checkpoint: Path, device: torch.device, size: int, batch: int) -> None:
        try:
            from ultralytics import YOLO
        except Exception as exc:
            raise RuntimeError("Ultralytics is required for detector-mAP checkpoint selection") from exc
        self.detector = YOLO(str(Path(checkpoint)))
        self.device = device
        self.size = int(size)
        self.batch = int(batch)

    def evaluate(self, adapter: TRAAdapter, dataset_root: Path, output_parent: Path) -> float:
        dataset_root = Path(dataset_root)
        val_images = sorted((dataset_root / "val" / "images").glob("*.jpg"))
        if not val_images:
            raise RuntimeError(f"No fixed validation images under {dataset_root / 'val' / 'images'}")
        was_training = adapter.training
        adapter.eval()
        output_parent.mkdir(parents=True, exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(prefix="tra_detector_val_", dir=str(output_parent)) as tmp:
                temp_root = Path(tmp)
                for image_path in val_images:
                    adapted = _adapt_bgr_image(adapter, read_image(image_path), self.size, self.device)
                    write_image(temp_root / "val" / "images" / image_path.name, adapted)
                    label_path = dataset_root / "val" / "labels" / f"{image_path.stem}.txt"
                    label_out = temp_root / "val" / "labels" / label_path.name
                    label_out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(label_path, label_out)
                write_data_yaml(temp_root)
                device_arg = str(self.device.index or 0) if self.device.type == "cuda" else "cpu"
                metrics = self.detector.val(
                    data=str(temp_root / "data.yaml"),
                    split="val",
                    imgsz=self.size,
                    batch=self.batch,
                    workers=0,
                    device=device_arg,
                    plots=False,
                    save_json=False,
                    verbose=False,
                    project=str(temp_root / "runs"),
                    name="checkpoint_selection",
                    exist_ok=True,
                )
                return float(metrics.box.map)
        finally:
            adapter.train(was_training)


@torch.inference_mode()
def _validate(
    model: TRAAdapter,
    loader: DataLoader,
    device: torch.device,
    identity_weight: float,
    gate_weight: float,
    feature_teacher: Optional[DetectorFeatureTeacher] = None,
    feature_weight: float = 0.20,
    amp_enabled: bool = False,
) -> float:
    was_training = model.training
    model.eval()
    total = 0.0
    for degraded, clean, masks in loader:
        degraded, clean, masks = degraded.to(device), clean.to(device), masks.to(device)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled and device.type == "cuda",
        ):
            adapted, aux = model(degraded, None)
            identity_adapted, identity_aux = model(clean, None)
            identity_masks = torch.zeros_like(masks)
            identity_masks[:, 0:1] = masks[:, 0:1]
            feature_loss = (
                feature_teacher.loss(adapted, clean, masks[:, 0:1])
                if feature_teacher is not None
                else None
            )
            losses = tra_losses(
                adapted,
                clean,
                degraded,
                masks,
                aux,
                identity_adapted=identity_adapted,
                identity_target=clean,
                identity_aux=identity_aux,
                identity_masks=identity_masks,
                detector_feature_loss=feature_loss,
                identity_weight=identity_weight,
                gate_weight=gate_weight,
                feature_weight=feature_weight,
            )
        total += float(losses["total"])
    result = total / max(1, len(loader))
    model.train(was_training)
    return result


def _checkpoint(
    model: TRAAdapter,
    args: argparse.Namespace,
    epoch: int,
    step: int,
    val_loss: float,
    detector_map: float,
) -> dict:
    config = {key: value for key, value in vars(args).items() if key != "func"}
    config["format_version"] = 7
    return {
        "model": model.state_dict(),
        "config": config,
        "epoch": epoch,
        "step": step,
        "val_loss": val_loss,
        "detector_map50_95": detector_map,
    }


def _is_better_checkpoint(
    detector_map: float,
    val_loss: float,
    best_map: float,
    best_val: float,
    min_map_delta: float,
    min_loss_delta: float,
    selection_metric: str = "validation_loss",
) -> bool:
    """Select consistently with the configured evaluation policy."""
    if selection_metric == "validation_loss":
        return val_loss < best_val - min_loss_delta
    if selection_metric != "adapted_detector_map":
        raise ValueError(f"Unknown checkpoint selection metric: {selection_metric}")
    return detector_map > best_map + min_map_delta or (
        abs(detector_map - best_map) <= min_map_delta and val_loss < best_val - min_loss_delta
    )


def _should_adapt_train_image(
    mode: Optional[str],
) -> bool:
    """Only the photometric-degradation branch passes through TRA."""
    return mode == "degrade"


def train(args: argparse.Namespace) -> Path:
    device = _device(args.device)
    if args.batch <= 0 or args.accumulate <= 0:
        raise ValueError("--batch and --accumulate must be positive")
    if not 0.0 <= args.min_teacher_ratio <= 1.0:
        raise ValueError("--min-teacher-ratio must be in [0, 1]")
    if args.feature_weight < 0 or args.detection_weight < 0:
        raise ValueError("detector supervision weights must be non-negative")
    if args.validate_every <= 0 or args.teacher_decay_steps <= 0:
        raise ValueError("--validate-every and --teacher-decay-steps must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    dataset_root = Path(args.dataset)
    train_items = sorted((dataset_root / "train" / "images").glob("*.jpg"))
    val_items = sorted((dataset_root / "val" / "images").glob("*.jpg"))
    if not train_items:
        raise RuntimeError(f"No training images found under {Path(args.dataset) / 'train' / 'images'}")
    if not val_items:
        raise RuntimeError(f"No independent validation images found under {dataset_root / 'val' / 'images'}")
    data = CorruptionDataset(
        dataset_root,
        size=args.size,
        seed=args.seed,
        items=train_items,
        return_labels=True,
    )
    val_data = CorruptionDataset(
        dataset_root,
        split="val",
        size=args.size,
        seed=args.seed + 10_000,
        items=val_items,
    )
    identity_root = Path(args.identity_dataset) if args.identity_dataset else Path(args.dataset)
    identity_data = IdentityDataset(
        identity_root,
        size=args.size,
        excluded_sources=[path.name for path in val_items],
    )
    print(
        f"[TRA] identity images={len(identity_data)} "
        f"excluded_degraded={identity_data.excluded_degraded} "
        f"excluded_validation_sources={identity_data.excluded_validation_sources}"
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        data,
        batch_size=args.batch,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
        collate_fn=collate_corruption_batch,
        generator=generator,
    )
    val_loader = DataLoader(val_data, batch_size=args.batch, shuffle=False, num_workers=0)
    identity_loader = DataLoader(
        identity_data,
        batch_size=args.batch,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model = TRAAdapter(base=args.base, bypass_threshold=args.bypass_threshold).to(device)
    needs_detector_teacher = args.feature_weight > 0 or args.detection_weight > 0
    if needs_detector_teacher and not args.detector_checkpoint:
        raise ValueError("--detector-checkpoint is required when detector supervision is enabled")
    if args.checkpoint_selection == "adapted_detector_map" and not args.detector_checkpoint:
        raise ValueError("--detector-checkpoint is required for adapted-detector-map selection")
    feature_teacher = (
        DetectorFeatureTeacher(
            Path(args.detector_checkpoint),
            device,
            object_weight=args.feature_object_weight,
            magnitude_weight=args.feature_magnitude_weight,
        )
        if args.feature_weight > 0 or args.detection_weight > 0
        else None
    )
    if feature_teacher is not None:
        print(
            f"[TRA] detector teacher={Path(args.detector_checkpoint).resolve()} "
            f"feature_weight={args.feature_weight} object_weight={args.feature_object_weight} "
            f"magnitude_weight={args.feature_magnitude_weight} detection_weight={args.detection_weight}"
        )
    map_validator = (
        DetectorMAPValidator(Path(args.detector_checkpoint), device, args.size, args.batch)
        if args.checkpoint_selection == "adapted_detector_map"
        else None
    )
    disc = PatchDiscriminator(base=max(16, args.base // 2)).to(device) if args.gan else None
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))
    dopt = torch.optim.Adam(disc.parameters(), lr=args.lr, betas=(0.5, 0.999)) if disc is not None else None
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    accumulation = max(1, int(args.accumulate))
    max_steps = int(args.max_steps)
    if max_steps <= 0:
        raise ValueError("--max-steps must be positive for the fixed-budget protocol")
    validate_every = max(1, int(args.validate_every))
    decay_steps = max(1, min(int(args.teacher_decay_steps), max_steps))
    print(
        f"[STEP 1/3] TRA pre-training on {len(data)} images, fixed validation={len(val_data)}, "
        f"device={device}, physical_batch={args.batch}, accumulate={accumulation}, "
        f"effective_batch={args.batch * accumulation}, optimizer_steps={max_steps}, amp={amp_enabled}"
    )
    best_map = float("-inf")
    best_val = float("inf")
    last_map = float("nan")
    last_val = float("inf")
    optimizer_step = 0
    micro_step = 0
    epoch = 1
    interval_total = 0.0
    interval_count = 0
    history_path = out.parent / "tra_selection_history.json"
    selection_history = []
    data.set_epoch(epoch)
    train_iter = iter(loader)
    identity_iter = iter(identity_loader)
    opt.zero_grad(set_to_none=True)
    if dopt is not None:
        dopt.zero_grad(set_to_none=True)
    model.train()
    while optimizer_step < max_steps:
        try:
            degraded, clean, masks, targets = next(train_iter)
        except StopIteration:
            epoch += 1
            data.set_epoch(epoch)
            train_iter = iter(loader)
            degraded, clean, masks, targets = next(train_iter)
        degraded = degraded.to(device, non_blocking=device.type == "cuda")
        clean = clean.to(device, non_blocking=device.type == "cuda")
        masks = masks.to(device, non_blocking=device.type == "cuda")
        try:
            identity_clean, identity_masks = next(identity_iter)
        except StopIteration:
            identity_iter = iter(identity_loader)
            identity_clean, identity_masks = next(identity_iter)
        identity_clean = identity_clean.to(device, non_blocking=device.type == "cuda")
        identity_masks = identity_masks.to(device, non_blocking=device.type == "cuda")
        next_step = optimizer_step + 1
        decay_progress = 1.0 if decay_steps == 1 else min(1.0, (next_step - 1) / (decay_steps - 1))
        teacher_ratio = 1.0 - decay_progress * (1.0 - args.min_teacher_ratio)
        if disc is not None:
            disc.requires_grad_(False)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            adapted, aux = model(degraded, masks, teacher_ratio=teacher_ratio)
            identity_adapted, identity_aux = model(identity_clean, None)
            feature_loss = (
                feature_teacher.loss(adapted, clean, masks[:, 0:1])
                if feature_teacher is not None and args.feature_weight > 0
                else None
            )
            detection_loss = (
                feature_teacher.supervised_loss(adapted, targets)
                if feature_teacher is not None and args.detection_weight > 0
                else None
            )
            losses = tra_losses(
                adapted,
                clean,
                degraded,
                masks,
                aux,
                disc,
                identity_adapted=identity_adapted,
                identity_target=identity_clean,
                identity_aux=identity_aux,
                identity_masks=identity_masks,
                detector_feature_loss=feature_loss,
                detector_detection_loss=detection_loss,
                identity_weight=args.identity_weight,
                gate_weight=args.gate_weight,
                feature_weight=args.feature_weight,
                detection_weight=args.detection_weight,
            )
        scaler.scale(losses["total"] / accumulation).backward()
        if disc is not None:
            disc.requires_grad_(True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                real, fake = disc(clean.detach()), disc(adapted.detach())
                dloss = torch.relu(1 - real).mean() + torch.relu(1 + fake).mean()
            scaler.scale(dloss / accumulation).backward()
        micro_step += 1
        interval_total += float(losses["total"].detach())
        interval_count += 1
        if micro_step % accumulation:
            continue
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        if dopt is not None:
            scaler.step(dopt)
            dopt.zero_grad(set_to_none=True)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        optimizer_step += 1
        should_validate = optimizer_step % validate_every == 0 or optimizer_step == max_steps
        if not should_validate:
            if optimizer_step == 1 or optimizer_step % 20 == 0:
                train_loss = interval_total / max(1, interval_count)
                print(
                    f"[TRA] step {optimizer_step:04d}/{max_steps} epoch={epoch} "
                    f"train={train_loss:.5f} teacher={teacher_ratio:.2f}"
                )
            continue
        train_loss = interval_total / max(1, interval_count)
        interval_total = 0.0
        interval_count = 0
        last_val = _validate(
            model,
            val_loader,
            device,
            args.identity_weight,
            args.gate_weight,
            feature_teacher if args.feature_weight > 0 else None,
            args.feature_weight,
            amp_enabled,
        )
        last_map = (
            map_validator.evaluate(model, dataset_root, out.parent)
            if map_validator is not None
            else float("nan")
        )
        improved = _is_better_checkpoint(
            last_map,
            last_val,
            best_map,
            best_val,
            args.min_map_delta,
            args.min_delta,
            args.checkpoint_selection,
        )
        if improved:
            best_map = last_map
            best_val = last_val
            torch.save(_checkpoint(model, args, epoch, optimizer_step, last_val, last_map), out)
        selection_history.append(
            {
                "optimizer_step": optimizer_step,
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": last_val,
                "detector_mAP50_95": last_map if map_validator is not None else None,
                "teacher_ratio": teacher_ratio,
                "selected": improved,
                "best_detector_mAP50_95": best_map if map_validator is not None else None,
                "best_validation_loss": best_val,
            }
        )
        history_path.write_text(
            json.dumps(
                {
                    "selection_metric": args.checkpoint_selection,
                    "tie_break": (
                        "validation_loss"
                        if args.checkpoint_selection == "adapted_detector_map"
                        else None
                    ),
                    "validation_split": str((dataset_root / "val").resolve()),
                    "history": selection_history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"[TRA] step {optimizer_step:04d}/{max_steps} epoch={epoch} train={train_loss:.5f} "
            f"val={last_val:.5f} "
            f"detector_mAP50-95={last_map:.5f} "
            f"best_val={best_val:.5f} teacher={teacher_ratio:.2f}"
        )
        model.train()
    torch.save(
        _checkpoint(model, args, epoch, optimizer_step, last_val, last_map),
        out.with_name(f"{out.stem}_last{out.suffix}"),
    )
    print(
        f"[STEP 2/3] Saved TRA checkpoint selected by {args.checkpoint_selection}: {out.resolve()} "
        f"(best validation loss={best_val:.5f})"
    )
    print("[STEP 3/3] TRA pre-training complete. Run main_foreman.py --stage adapt to export adapted images.")
    return out


def export_adapted(args: argparse.Namespace) -> Path:
    device = _device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if int(ckpt.get("config", {}).get("format_version", 1)) < 7:
        print("[WARN] Legacy TRA checkpoint detected. Retrain TRA with the final FOREMAN objective.")
    checkpoint_config = ckpt.get("config", {})
    checkpoint_threshold = float(checkpoint_config.get("bypass_threshold", 0.10))
    export_threshold = checkpoint_threshold if args.bypass_threshold is None else float(args.bypass_threshold)
    if not 0.0 <= export_threshold < 1.0:
        raise ValueError("--bypass-threshold must be in [0, 1)")
    residual_scale = float(getattr(args, "residual_scale", 1.0))
    if not 0.0 <= residual_scale <= 1.0:
        raise ValueError("--residual-scale must be in [0, 1]")
    model = TRAAdapter(
        base=int(checkpoint_config.get("base", 32)),
        bypass_threshold=export_threshold,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    src = Path(args.dataset)
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    print(f"[STEP 1/3] Exporting FOREMAN images to {out.resolve()}")
    source_manifest_path = src / "augmentation_manifest.json"
    source_metadata = {}
    if source_manifest_path.exists():
        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
        source_metadata = {
            str(item["name"]): {
                "mode": str(item.get("mode", "")),
                "branch": str(item.get("branch", "")),
                "source": str(item.get("source", "")),
            }
            for item in source_manifest.get("generated", [])
            if item.get("name")
        }
    adaptation_manifest = {
        "version": 3,
        "seed": args.seed,
        "training_degradation_source": "synthetic_extcon_five_condition",
        "real_paired_supervision": False,
        "checkpoint_bypass_threshold": checkpoint_threshold,
        "export_bypass_threshold": export_threshold,
        "residual_scale": residual_scale,
        "evaluation_policy": "adapted" if args.adapt_eval else "raw_original",
        "policy": (
            "adapt degradation training branch and evaluation splits"
            if args.adapt_eval
            else "adapt degradation training branch only; preserve raw validation/test"
        ),
        "images": [],
    }
    adapted_diagnostics = []
    for split in ["train", "val", "test"]:
        for p in sorted((src / split / "images").glob("*.jpg")):
            metadata = source_metadata.get(p.name, {})
            source_mode = metadata.get("mode")
            should_adapt = (
                _should_adapt_train_image(source_mode)
                if split == "train"
                else bool(args.adapt_eval)
            )
            dst = out / split / "images" / p.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            diagnostics = {
                "active_pixel_fraction": 0.0,
                "gate_mean": 0.0,
                "gate_max": 0.0,
                "evidence_mean": 0.0,
                "residual_l1": 0.0,
            }
            if not should_adapt:
                shutil.copy2(p, dst)
            else:
                # No validation/test labels are read. The learned residual is
                # applied at native resolution and the mask student runs alone.
                adapted_image, diagnostics = _adapt_bgr_image_with_diagnostics(
                    model,
                    read_image(p),
                    args.size,
                    device,
                    residual_scale=residual_scale,
                )
                write_image(dst, adapted_image)
                adapted_diagnostics.append(diagnostics)
            adaptation_manifest["images"].append(
                {
                    "split": split,
                    "name": p.name,
                    "source": metadata.get("source"),
                    "branch": metadata.get("branch") or ("original" if split == "train" else "evaluation"),
                    "source_mode": source_mode,
                    "adapted": should_adapt,
                    **diagnostics,
                }
            )
            lab_src = src / split / "labels" / f"{p.stem}.txt"
            lab_dst = out / split / "labels" / lab_src.name
            lab_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(lab_src, lab_dst)
    for f in ["split.json", "augmentation_manifest.json"]:
        p = src / f
        if p.exists():
            (out / f).write_bytes(p.read_bytes())
    keys = ["active_pixel_fraction", "gate_mean", "gate_max", "evidence_mean", "residual_l1"]
    adaptation_manifest["summary"] = {
        "total_images": len(adaptation_manifest["images"]),
        "adapted_images": len(adapted_diagnostics),
        **{
            f"adapted_{key}_mean": (
                float(np.mean([item[key] for item in adapted_diagnostics]))
                if adapted_diagnostics
                else 0.0
            )
            for key in keys
        },
    }
    (out / "adaptation_manifest.json").write_text(
        json.dumps(adaptation_manifest, indent=2),
        encoding="utf-8",
    )
    write_data_yaml(out)
    print(f"[STEP 2/3] Export complete: {sum(1 for _ in (out / 'train' / 'images').glob('*.jpg'))} train images")
    print("[STEP 3/3] Use the exported folder as the YOLO training dataset.")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train")
    p.add_argument("--dataset", required=True)
    p.add_argument("--identity-dataset", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accumulate", type=int, default=2)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--base", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-teacher-ratio", type=float, default=0.0)
    p.add_argument("--teacher-decay-steps", type=int, default=800)
    p.add_argument("--validate-every", type=int, default=200)
    p.add_argument("--min-delta", type=float, default=1e-4)
    p.add_argument("--min-map-delta", type=float, default=1e-5)
    p.add_argument(
        "--checkpoint-selection",
        choices=["validation_loss", "adapted_detector_map"],
        default="validation_loss",
    )
    p.add_argument("--identity-weight", type=float, default=0.35)
    p.add_argument("--gate-weight", type=float, default=0.05)
    p.add_argument("--bypass-threshold", type=float, default=0.10)
    p.add_argument("--detector-checkpoint", default=None)
    p.add_argument("--feature-weight", type=float, default=0.20)
    p.add_argument("--feature-object-weight", type=float, default=3.0)
    p.add_argument("--feature-magnitude-weight", type=float, default=0.25)
    p.add_argument("--detection-weight", type=float, default=0.05)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--gan", action="store_true")
    p.add_argument("--device", default="auto")
    p.set_defaults(func=train)
    p = sub.add_parser("export")
    p.add_argument("--dataset", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bypass-threshold", type=float, default=None)
    p.add_argument(
        "--residual-scale",
        type=float,
        default=1.0,
        help="multiply the exported TRA residual by a fixed value in [0, 1]",
    )
    p.add_argument(
        "--adapt-eval",
        action="store_true",
        help="adapt validation/test images; disabled in the raw-evaluation protocol",
    )
    p.add_argument("--device", default="auto")
    p.set_defaults(func=export_adapted)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
