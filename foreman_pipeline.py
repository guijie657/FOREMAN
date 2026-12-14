"""Utilities for the FOREMAN low-data ExtCon pipeline.

The implementation deliberately separates *offline data augmentation* from the
optional Teacher-Routed Adapter. This makes every experiment
reproducible and, more importantly, prevents augmented test images from leaking
into the benchmark.
"""

from __future__ import annotations

import json
import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


CLASS_NAMES = [
    "Worker",
    "Tower crane",
    "Hanging hook",
    "Vehicle crane",
    "Roller",
    "Bulldozer",
    "Excavator",
    "Truck",
    "Loader",
    "Pump truck",
    "Concrete mixer",
    "Pile driver",
    "Other vehicle",
]

# Fixed synthetic corruption library for the ExtCon protocol.  The COCO
# annotation file records objects, not a per-image degradation label, so these
# are protocol-level modes rather than claims about which corruption appears
# in each original image.  Keep this list identical across augmentation
# manifests and future ablation reports.
EXTCON_DEGRADATION_MODES = (
    "low_light",
    "intense_light",
    "fog",
    "dust",
    "rain",
)
EXTCON_DEGRADATION_SEVERITY = (0.15, 0.55)


def read_image(path: Path) -> np.ndarray:
    """Read an image robustly on Windows, including non-ASCII paths."""
    path = Path(path)
    raw = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot decode image: {path}")
    return image


def write_image(path: Path, image: np.ndarray, quality: int = 95) -> None:
    """Write an image robustly on Windows, including non-ASCII paths."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)] if ext in {".jpg", ".jpeg"} else []
    ok, encoded = cv2.imencode(ext, image, params)
    if not ok:
        raise RuntimeError(f"Cannot encode image: {path}")
    encoded.tofile(str(path))


@dataclass
class ObjectAnn:
    cls: int
    bbox: Tuple[float, float, float, float]  # absolute x, y, w, h
    polygon: Optional[np.ndarray] = None  # absolute Nx2 polygon


@dataclass
class ImageRecord:
    name: str
    width: int
    height: int
    anns: List[ObjectAnn]


def _clip_box(box: Sequence[float], width: int, height: int) -> Optional[Tuple[float, float, float, float]]:
    x, y, w, h = [float(v) for v in box]
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + w), min(float(height), y + h)
    if x2 - x1 < 2.0 or y2 - y1 < 2.0:
        return None
    return x1, y1, x2 - x1, y2 - y1


def _polygon_from_coco(segmentation: object) -> Optional[np.ndarray]:
    if not isinstance(segmentation, list) or not segmentation:
        return None
    # ExtCon uses one polygon per instance.  If several are present, use the
    # longest one; this is safer than silently concatenating unrelated rings.
    candidates = [p for p in segmentation if isinstance(p, list) and len(p) >= 6]
    if not candidates:
        return None
    p = max(candidates, key=len)
    arr = np.asarray(p, dtype=np.float32).reshape(-1, 2)
    return arr if len(arr) >= 3 else None


def load_extcon(root: Path) -> Dict[str, ImageRecord]:
    """Load ExtCon COCO metadata and return records keyed by image filename."""
    root = Path(root)
    ann_path = root / "extcon_gt.json"
    image_dir = root / "images"
    if not ann_path.exists():
        raise FileNotFoundError(f"Missing {ann_path}")
    if not image_dir.exists():
        raise FileNotFoundError(f"Missing {image_dir}")
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    by_id = {
        int(x["id"]): ImageRecord(str(x["file_name"]), int(x["width"]), int(x["height"]), [])
        for x in data.get("images", [])
    }
    for ann in data.get("annotations", []):
        rec = by_id.get(int(ann["image_id"]))
        if rec is None:
            continue
        box = _clip_box(ann.get("bbox", []), rec.width, rec.height)
        if box is None:
            continue
        rec.anns.append(ObjectAnn(int(ann["category_id"]), box, _polygon_from_coco(ann.get("segmentation"))))
    records = {r.name: r for r in by_id.values() if (image_dir / r.name).exists()}
    if not records:
        raise RuntimeError(f"No ExtCon images found in {image_dir}")
    return records


def read_yolo_label(path: Path, width: int, height: int) -> List[ObjectAnn]:
    anns: List[ObjectAnn] = []
    if not path.exists():
        return anns
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.strip().split()
        if len(fields) < 5:
            continue
        cls, xc, yc, nw, nh = int(float(fields[0])), *map(float, fields[1:5])
        w, h = nw * width, nh * height
        anns.append(ObjectAnn(cls, (xc * width - w / 2, yc * height - h / 2, w, h)))
    return anns


def write_yolo_label(path: Path, anns: Sequence[ObjectAnn], width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for ann in anns:
        box = _clip_box(ann.bbox, width, height)
        if box is None:
            continue
        x, y, w, h = box
        xc, yc = (x + w / 2) / width, (y + h / 2) / height
        lines.append(f"{int(ann.cls)} {xc:.6f} {yc:.6f} {w / width:.6f} {h / height:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def object_attention(height: int, width: int, anns: Sequence[ObjectAnn], dilation: int = 12) -> np.ndarray:
    """Soft object-priority map used by CutMix and Copy-Paste."""
    mask = np.zeros((height, width), dtype=np.float32)
    for ann in anns:
        box = _clip_box(ann.bbox, width, height)
        if box is None:
            continue
        x, y, w, h = [int(round(v)) for v in box]
        mask[y : y + h, x : x + w] = 1.0
    if dilation > 0:
        k = max(3, int(dilation) * 2 + 1)
        mask = cv2.dilate(mask, np.ones((k, k), np.uint8), iterations=1)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(2.0, dilation / 2))
    return np.clip(mask, 0.0, 1.0)


def apply_degradation(image: np.ndarray, mode: str, severity: float, rng: random.Random) -> np.ndarray:
    """Generate a deterministic, label-preserving extreme appearance."""
    x = image.astype(np.float32) / 255.0
    s = float(np.clip(severity, 0.0, 1.0))
    if mode == "low_light":
        gamma = 1.0 + 2.1 * s
        x = np.power(np.clip(x, 0, 1), gamma)
        x *= 1.0 - 0.28 * s
    elif mode == "intense_light":
        x = np.clip(x * (1.0 + 0.75 * s) + 0.08 * s, 0, 1)
    elif mode == "fog":
        h, w = x.shape[:2]
        haze = cv2.GaussianBlur(rng.random() * np.ones((h, w), np.float32), (0, 0), 3)
        yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        haze = np.clip(0.15 + 0.5 * s * (0.35 + 0.65 * yy), 0, 0.85)
        x = x * (1.0 - haze[..., None]) + 0.92 * haze[..., None]
    elif mode == "dust":
        h, w = x.shape[:2]
        noise = rng.random() * np.ones((h, w), np.float32)
        noise = cv2.GaussianBlur(noise, (0, 0), max(2, min(h, w) / 30))
        noise = (noise - noise.min()) / (np.ptp(noise) + 1e-6)
        veil = (0.15 + 0.55 * s * noise)[..., None]
        x = x * (1.0 - veil) + np.array([0.72, 0.67, 0.55], np.float32) * veil
    elif mode == "rain":
        h, w = x.shape[:2]
        overlay = np.zeros_like(x)
        n = max(10, int(h * w / 12000 * s))
        for _ in range(n):
            px, py = rng.randrange(max(1, w)), rng.randrange(max(1, h))
            length = rng.randrange(6, max(7, int(20 * s) + 7))
            cv2.line(overlay, (px, py), (min(w - 1, px + 2), min(h - 1, py + length)), (0.8, 0.85, 0.95), 1)
        x = np.clip(x * (1.0 - 0.25 * s) + overlay * 0.45 * s, 0, 1)
    else:
        raise ValueError(f"Unsupported ExtCon degradation mode: {mode}")
    return np.uint8(np.clip(x * 255.0, 0, 255))


def _abs_ann_from_record(rec: ImageRecord, width: int, height: int) -> List[ObjectAnn]:
    sx, sy = width / rec.width, height / rec.height
    out = []
    for ann in rec.anns:
        x, y, w, h = ann.bbox
        poly = ann.polygon * np.array([sx, sy], dtype=np.float32) if ann.polygon is not None else None
        out.append(ObjectAnn(ann.cls, (x * sx, y * sy, w * sx, h * sy), poly))
    return out


def _box_intersection_ratio(box: Sequence[float], rect: Sequence[float]) -> float:
    x, y, w, h = box
    rx, ry, rw, rh = rect
    ix1, iy1 = max(x, rx), max(y, ry)
    ix2, iy2 = min(x + w, rx + rw), min(y + h, ry + rh)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    return inter / (w * h + 1e-6)


def attention_guided_cutmix(
    image: np.ndarray,
    anns: Sequence[ObjectAnn],
    donor: np.ndarray,
    donor_anns: Sequence[ObjectAnn],
    rng: random.Random,
) -> Tuple[np.ndarray, List[ObjectAnn]]:
    """Paste a donor rectangle into low-attention background, preserving labels."""
    h, w = image.shape[:2]
    donor_h0, donor_w0 = donor.shape[:2]
    donor = cv2.resize(donor, (w, h), interpolation=cv2.INTER_LINEAR)
    donor_anns = [
        ObjectAnn(a.cls, (a.bbox[0] * w / donor_w0, a.bbox[1] * h / donor_h0, a.bbox[2] * w / donor_w0, a.bbox[3] * h / donor_h0), a.polygon)
        for a in donor_anns
    ]
    att = object_attention(h, w, anns, dilation=max(6, min(h, w) // 40))
    lam = rng.uniform(0.35, 0.65)
    rw, rh = max(8, int(w * math.sqrt(1 - lam))), max(8, int(h * math.sqrt(1 - lam)))
    for _ in range(60):
        x, y = rng.randrange(max(1, w - rw + 1)), rng.randrange(max(1, h - rh + 1))
        rect = (x, y, rw, rh)
        max_receiver_occlusion = max(
            (_box_intersection_ratio(ann.bbox, rect) for ann in anns),
            default=0.0,
        )
        if (
            float(att[y : y + rh, x : x + rw].mean()) < 0.18
            and max_receiver_occlusion <= 0.15
        ):
            break
    else:
        # Keeping receiver boxes after a forced paste corrupts labels when the
        # pasted area hides an object. Skip CutMix if no safe placement exists.
        return image.copy(), list(anns)
    out = image.copy()
    out[y : y + rh, x : x + rw] = donor[y : y + rh, x : x + rw]
    out_anns = list(anns)
    for ann in donor_anns:
        if _box_intersection_ratio(ann.bbox, rect) < 0.50:
            continue
        bx, by, bw, bh = ann.bbox
        clipped = _clip_box((max(bx, x), max(by, y), min(bx + bw, x + rw) - max(bx, x), min(by + bh, y + rh) - max(by, y)), w, h)
        if clipped is not None:
            out_anns.append(ObjectAnn(ann.cls, clipped))
    return out, out_anns


def attention_guided_mixup(
    image: np.ndarray,
    anns: Sequence[ObjectAnn],
    donor: np.ndarray,
    donor_anns: Sequence[ObjectAnn],
    rng: random.Random,
) -> Tuple[np.ndarray, List[ObjectAnn]]:
    h, w = image.shape[:2]
    donor = cv2.resize(donor, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha = rng.uniform(0.65, 0.85)
    return cv2.addWeighted(image, alpha, donor, 1 - alpha, 0), list(anns) + list(donor_anns)


def polygon_copy_paste(
    image: np.ndarray,
    anns: Sequence[ObjectAnn],
    donor: np.ndarray,
    donor_anns: Sequence[ObjectAnn],
    rng: random.Random,
    target_cls: Optional[int] = None,
) -> Tuple[np.ndarray, List[ObjectAnn]]:
    """Copy one annotated polygon to a safe background position.

    ExtCon provides segmentation polygons in ``extcon_gt.json``.  If a polygon
    is unavailable, the operation falls back to a rounded bounding-box mask;
    this fallback is explicitly a box-guided Copy-Paste, not a SAM mask.
    """
    h, w = image.shape[:2]
    candidates = [
        a
        for a in donor_anns
        if (target_cls is None or a.cls == target_cls) and (a.polygon is not None or a.bbox[2] > 4)
    ]
    if not candidates:
        return image, list(anns)
    ann = rng.choice(candidates)
    scale = rng.uniform(0.7, 1.25)
    x, y, bw, bh = ann.bbox
    cx, cy = max(0, int(x)), max(0, int(y))
    x2, y2 = min(donor.shape[1], int(x + bw)), min(donor.shape[0], int(y + bh))
    source_crop = donor[cy:y2, cx:x2]
    if source_crop.size == 0:
        return image, list(anns)
    mask = np.zeros(source_crop.shape[:2], np.uint8)
    if ann.polygon is not None:
        poly = ann.polygon - np.array([cx, cy], np.float32)
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 255)
    else:
        cv2.rectangle(mask, (1, 1), (mask.shape[1] - 2, mask.shape[0] - 2), 255, -1)
    nw = min(w, max(4, int(source_crop.shape[1] * scale)))
    nh = min(h, max(4, int(source_crop.shape[0] * scale)))
    crop = cv2.resize(source_crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    # Avoid placing the new object over an existing object whenever possible.
    att = object_attention(h, w, anns, dilation=max(3, min(h, w) // 60))
    for _ in range(60):
        px, py = rng.randrange(max(1, w - nw + 1)), rng.randrange(max(1, h - nh + 1))
        rect = (px, py, nw, nh)
        max_receiver_occlusion = max(
            (_box_intersection_ratio(receiver.bbox, rect) for receiver in anns),
            default=0.0,
        )
        if (
            float(att[py : py + nh, px : px + nw].mean()) < 0.10
            and max_receiver_occlusion <= 0.10
        ):
            break
    else:
        return image.copy(), list(anns)
    roi = image[py : py + nh, px : px + nw]
    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    out = (roi * (1 - alpha) + crop * alpha).astype(np.uint8)
    result = image.copy()
    result[py : py + nh, px : px + nw] = out
    return result, list(anns) + [ObjectAnn(ann.cls, (px, py, nw, nh))]


def mild_geometry(
    image: np.ndarray,
    anns: Sequence[ObjectAnn],
    rng: random.Random,
    max_degrees: float = 5.0,
    max_translate: float = 0.05,
    min_scale: float = 0.90,
    max_scale: float = 1.10,
    min_visible: float = 0.40,
) -> Tuple[np.ndarray, List[ObjectAnn]]:
    """Apply a mild affine transform and update every box/polygon exactly."""
    h, w = image.shape[:2]
    angle = rng.uniform(-max_degrees, max_degrees)
    scale = rng.uniform(min_scale, max_scale)
    tx = rng.uniform(-max_translate, max_translate) * w
    ty = rng.uniform(-max_translate, max_translate) * h
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale).astype(np.float32)
    matrix[:, 2] += np.asarray([tx, ty], dtype=np.float32)
    transformed = cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )
    output_anns: List[ObjectAnn] = []
    for ann in anns:
        x, y, bw, bh = ann.bbox
        corners = np.asarray(
            [[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]],
            dtype=np.float32,
        )
        warped = cv2.transform(corners[None, ...], matrix)[0]
        raw_x1, raw_y1 = warped.min(axis=0)
        raw_x2, raw_y2 = warped.max(axis=0)
        raw_area = max(0.0, float(raw_x2 - raw_x1)) * max(0.0, float(raw_y2 - raw_y1))
        clipped = _clip_box(
            (float(raw_x1), float(raw_y1), float(raw_x2 - raw_x1), float(raw_y2 - raw_y1)),
            w,
            h,
        )
        if clipped is None:
            continue
        visible_area = clipped[2] * clipped[3]
        if raw_area <= 0 or visible_area / raw_area < min_visible:
            continue
        polygon = None
        if ann.polygon is not None:
            polygon = cv2.transform(ann.polygon.astype(np.float32)[None, ...], matrix)[0]
            polygon[:, 0] = np.clip(polygon[:, 0], 0, w - 1)
            polygon[:, 1] = np.clip(polygon[:, 1], 0, h - 1)
        output_anns.append(ObjectAnn(ann.cls, clipped, polygon))
    return transformed, output_anns


def augment_once(
    name: str,
    records: Dict[str, ImageRecord],
    image_dir: Path,
    rng: random.Random,
    mode: str = "auto",
    target_cls: Optional[int] = None,
) -> Tuple[np.ndarray, List[ObjectAnn]]:
    rec = records[name]
    image = read_image(image_dir / name)
    h, w = image.shape[:2]
    anns = _abs_ann_from_record(rec, w, h)
    if mode == "auto":
        # The default protocol uses label-safe geometry and photometric
        # corruption only.  Copy-Paste remains available by explicit request
        # The primary protocol uses only the original plus these two branches.
        mode = rng.choice(["degrade", "mild_geometry"])
    if mode == "degrade":
        return apply_degradation(
            image,
            rng.choice(EXTCON_DEGRADATION_MODES),
            rng.uniform(*EXTCON_DEGRADATION_SEVERITY),
            rng,
        ), anns
    if mode == "mild_geometry":
        return mild_geometry(image, anns, rng)
    donor_names = [
        donor_name
        for donor_name, donor_record in records.items()
        if target_cls is None or any(ann.cls == target_cls for ann in donor_record.anns)
    ]
    donor_name = rng.choice(donor_names or list(records.keys()))
    donor = read_image(image_dir / donor_name)
    donor_rec = records[donor_name]
    donor_anns = _abs_ann_from_record(donor_rec, donor.shape[1], donor.shape[0])
    if mode == "cutmix":
        return attention_guided_cutmix(image, anns, donor, donor_anns, rng)
    if mode == "mixup":
        return attention_guided_mixup(image, anns, donor, _abs_ann_from_record(donor_rec, w, h), rng)
    if mode == "copy_paste":
        return polygon_copy_paste(image, anns, donor, donor_anns, rng, target_cls=target_cls)
    raise ValueError(f"Unknown augmentation mode: {mode}")


def _copy_record(name: str, src_root: Path, dst_root: Path, rec: ImageRecord) -> None:
    src = src_root / "images" / name
    image = read_image(src)
    h, w = image.shape[:2]
    dst_img = dst_root / "images" / name
    dst_lab = dst_root / "labels" / f"{Path(name).stem}.txt"
    dst_img.parent.mkdir(parents=True, exist_ok=True)
    write_image(dst_img, image)
    write_yolo_label(dst_lab, _abs_ann_from_record(rec, w, h), w, h)


def make_fewshot_split(
    root: Path,
    out_root: Path,
    shots: int,
    seed: int,
    split_seed: int = 2026,
    test_ratio: float = 0.20,
    val_ratio: float = 0.15,
) -> Dict[str, object]:
    """Create fixed, disjoint image splits and copy their labels/images."""
    root, out_root = Path(root), Path(out_root)
    records = load_extcon(root)
    names = sorted(records)
    split_rng = random.Random(split_seed)
    split_rng.shuffle(names)
    n_test = max(1, int(round(len(names) * test_ratio)))
    n_val = max(1, int(round(len(names) * val_ratio)))
    test = names[:n_test]
    val = names[n_test : n_test + n_val]
    pool = names[n_test + n_val :]
    train_rng = random.Random(seed)
    if shots and shots > 0:
        train_set = set()
        for cls in range(len(CLASS_NAMES)):
            eligible = [n for n in pool if any(a.cls == cls for a in records[n].anns)]
            train_rng.shuffle(eligible)
            train_set.update(eligible[: min(shots, len(eligible))])
        train = sorted(train_set)
    else:
        train = sorted(pool)
    split = {
        "seed": seed,
        "split_seed": split_seed,
        "shots": shots,
        "train": train,
        "val": sorted(val),
        "test": sorted(test),
    }
    if out_root.exists():
        shutil.rmtree(out_root)
    for subset in ["train", "val", "test"]:
        subset_names = split[subset]
        subset_root = out_root / subset
        for name in subset_names:
            _copy_record(name, root, subset_root, records[name])
    (out_root / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    return split


def generate_augmented_train(
    base_root: Path,
    source_root: Path,
    records: Dict[str, ImageRecord],
    repeats: int,
    seed: int,
) -> Path:
    """Create paired structural and degradation views for every train source."""
    if repeats < 0:
        raise ValueError("augmentation repeats must be non-negative")
    base_root, source_root = Path(base_root), Path(source_root)
    out_root = base_root.parent / "augmented"
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True)
    rng = random.Random(seed)
    base_split = json.loads((base_root / "split.json").read_text(encoding="utf-8"))
    train_names = base_split["train"]
    augmentation_manifest = {
        "version": 3,
        "seed": seed,
        "repeats": repeats,
        "policy": {
            "branches_per_repeat": ["structural", "degradation"],
            "structural": {"mild_geometry": 1.0, "copy_paste": 0.0},
            "degradation": {
                "modes": list(EXTCON_DEGRADATION_MODES),
                "sampling": "uniform",
                "severity_range": list(EXTCON_DEGRADATION_SEVERITY),
            },
            "cutmix": 0.0,
            "mixup": 0.0,
        },
        "generated": [],
    }
    # Copy original train/val/test first.  The augmented variant therefore has
    # exactly the same evaluation images and labels as the baseline variant.
    for subset in ["train", "val", "test"]:
        src_subset = base_root / subset
        dst_subset = out_root / subset
        for img in (src_subset / "images").glob("*.jpg"):
            dst_subset.joinpath("images").mkdir(parents=True, exist_ok=True)
            shutil.copy2(img, dst_subset / "images" / img.name)
            lab = src_subset / "labels" / f"{img.stem}.txt"
            dst_subset.joinpath("labels").mkdir(parents=True, exist_ok=True)
            shutil.copy2(lab, dst_subset / "labels" / lab.name)
    # Only training images can act as donors.  Validation and test images are
    # deliberately excluded to prevent augmentation leakage.
    donor_records = {n: records[n] for n in train_names}
    image_dir = source_root / "images"
    for idx, name in enumerate(train_names):
        for rep in range(repeats):
            branch_specs = [
                ("structural", "mild_geometry", None),
                ("degradation", "degrade", None),
            ]
            for branch, mode, branch_target_cls in branch_specs:
                image, anns = augment_once(
                    name,
                    donor_records,
                    image_dir,
                    rng,
                    mode=mode,
                    target_cls=branch_target_cls,
                )
                out_name = f"{branch}_{idx:05d}_{rep:02d}_{Path(name).stem}.jpg"
                dst_img = out_root / "train" / "images" / out_name
                dst_lab = out_root / "train" / "labels" / f"{Path(out_name).stem}.txt"
                dst_img.parent.mkdir(parents=True, exist_ok=True)
                write_image(dst_img, image)
                write_yolo_label(dst_lab, anns, image.shape[1], image.shape[0])
                augmentation_manifest["generated"].append(
                    {
                        "name": out_name,
                        "source": name,
                        "branch": branch,
                        "mode": mode,
                        "target_class": branch_target_cls,
                    }
                )
    augmented_split = dict(base_split)
    augmented_split["train"] = train_names
    (out_root / "split.json").write_text(
        json.dumps(augmented_split, indent=2),
        encoding="utf-8",
    )
    (out_root / "augmentation_manifest.json").write_text(
        json.dumps(augmentation_manifest, indent=2),
        encoding="utf-8",
    )
    return out_root


def write_data_yaml(dataset_root: Path) -> Path:
    dataset_root = Path(dataset_root).resolve()
    yaml_path = dataset_root / "data.yaml"
    # YAML is written manually to avoid making PyYAML a hard dependency.
    lines = [f"path: {dataset_root.as_posix()}", "train: train/images", "val: val/images", "test: test/images", f"nc: {len(CLASS_NAMES)}", "names:"]
    lines.extend([f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES)])
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path
