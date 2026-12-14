"""Main entry point for FOREMAN low-data ExtCon experiments.

Examples (PowerShell):

  python main_foreman.py --stage prepare --shots 10 --aug-repeats 1
  python main_foreman.py --stage tra --shots 10 --tra-steps 2000 --tra-batch 2 --tra-accumulate 4
  python main_foreman.py --stage adapt --shots 10 --residual-scale 0.50
  python main_foreman.py --stage train --shots 10 --variant baseline --yolo-epochs 150
  python main_foreman.py --stage all --shots 10 --variant foreman --device 0

The script prints numbered progress messages.  A few-shot split is fixed by
``--seed`` and stored in ``runs/<name>/base/split.json``; validation and test
images are never augmented.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

from foreman_pipeline import (
    CLASS_NAMES,
    EXTCON_DEGRADATION_MODES,
    generate_augmented_train,
    load_extcon,
    make_fewshot_split,
    write_data_yaml,
)


def say(step: int, total: int, message: str) -> None:
    print(f"\n[STEP {step}/{total}] {message}")


def usable_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    requested = str(requested).lower()
    allow_cpu_fallback = requested == "auto"
    index = 0 if requested in {"auto", "cuda"} else int(requested.removeprefix("cuda:"))
    if torch.cuda.is_available():
        try:
            x = torch.zeros(1, device=f"cuda:{index}")
            _ = x + 1
            print(f"[INFO] CUDA is usable: {torch.cuda.get_device_name(index)}")
            return str(index)
        except Exception as exc:
            print(f"[WARN] CUDA is visible but cannot execute kernels: {exc}")
    if not allow_cpu_fallback:
        raise RuntimeError(
            f"CUDA device {index} was requested but is not usable. Install a CUDA-compatible "
            "PyTorch build or use --device cpu explicitly."
        )
    print("[INFO] Using CPU")
    return "cpu"


def prepare(args: argparse.Namespace) -> tuple[Path, Path]:
    work = Path(args.workdir).resolve()
    base = work / f"shots_{args.shots}" / "base"
    aug = work / f"shots_{args.shots}" / "augmented"
    root = Path(args.data_root).resolve()
    records = load_extcon(root)
    say(1, 4, f"Indexing ExtCon: {len(records)} images, {len(CLASS_NAMES)} classes")
    split = make_fewshot_split(
        root,
        base,
        args.shots,
        args.seed,
        split_seed=args.split_seed,
        test_ratio=args.test_ratio,
        val_ratio=args.val_ratio,
    )
    write_data_yaml(base)
    print(f"[INFO] Split sizes: train={len(split['train'])}, val={len(split['val'])}, test={len(split['test'])}")
    say(2, 4, f"Generating paired structural/degradation views ({args.aug_repeats} pair per train image)")
    aug = generate_augmented_train(base, root, records, args.aug_repeats, args.seed + 1)
    write_data_yaml(aug)
    say(3, 4, "Writing reproducibility metadata")
    meta = {
        "protocol_version": "6.1-router-raw-eval",
        "data_root": str(root),
        "shots": args.shots,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "aug_repeats": args.aug_repeats,
        "views_per_source": 1 + 2 * args.aug_repeats,
        "branches": ["original", "structural", "degradation"],
        "structural_policy": ["mild_geometry"],
        "degradation_modes": list(EXTCON_DEGRADATION_MODES),
        "degradation_source": "synthetic_extcon_five_condition",
        "real_paired_supervision": False,
        "foreman_policy": "TRA adapts the degradation branch only; validation/test remain raw",
        "class_names": CLASS_NAMES,
    }
    (base.parent / "experiment.json").parent.mkdir(parents=True, exist_ok=True)
    (base.parent / "experiment.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    say(4, 4, "Preparation complete")
    print(f"[INFO] Baseline dataset: {base}")
    print(f"[INFO] Augmented dataset: {aug}")
    return base, aug


def train_yolo(dataset: Path, args: argparse.Namespace, tag: str) -> None:
    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError("Ultralytics is required for --stage train. Install requirements.txt") from exc
    device = usable_device(args.device)
    model_path = args.model
    train_epochs = args.yolo_epochs
    train_patience = args.patience
    print(
        f"[TRAIN] variant={tag}, model={model_path}, data={dataset / 'data.yaml'}, "
        f"device={device}, epochs={train_epochs}, batch={args.batch}"
    )
    model = YOLO(model_path)
    project = Path(args.workdir).resolve() / "yolo_runs"
    project.mkdir(parents=True, exist_ok=True)
    model.train(
        data=str(dataset / "data.yaml"),
        epochs=train_epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=0,
        device=device,
        project=str(project),
        name=f"shots_{args.shots}_{tag}",
        pretrained=True,
        patience=train_patience,
        cos_lr=True,
        close_mosaic=10,
        seed=args.seed,
        deterministic=True,
        amp=True,
        degrees=5.0,
        translate=0.05,
        scale=0.10,
        shear=0.0,
        perspective=0.0,
        mosaic=0.0,
        mixup=0.0,
        cutmix=0.0,
        copy_paste=0.0,
        exist_ok=True,
    )
    print(f"[TRAIN] Finished {tag}. Weights are under {project / f'shots_{args.shots}_{tag}' / 'weights'}")


def run(args: argparse.Namespace) -> None:
    total = {"prepare": 1, "tra": 1, "adapt": 1, "train": 1, "all": 4}[args.stage]
    device = usable_device(args.device)
    work = Path(args.workdir).resolve() / f"shots_{args.shots}"
    base = work / "base"
    aug = work / "augmented"
    root = Path(args.data_root).resolve()
    if args.stage in {"prepare", "all"}:
        base, aug = prepare(args)
        if args.stage == "prepare":
            return
    if not base.exists():
        raise FileNotFoundError(f"Run --stage prepare first: {base}")
    if args.stage == "all" and not args.detector_checkpoint:
        baseline_weights = (
            Path(args.workdir).resolve()
            / "yolo_runs"
            / f"shots_{args.shots}_baseline"
            / "weights"
            / "best.pt"
        )
        if not baseline_weights.exists():
            say(1, total, "Training baseline detector for the frozen construction-task teacher")
            train_yolo(base, args, "baseline")
        args.detector_checkpoint = str(baseline_weights)
    if args.stage in {"tra", "all"}:
        say(1, total, "Pre-training the Teacher-Routed Adapter on synthetic extreme corruptions")
        import subprocess
        ckpt = work / "tra" / "tra.pt"
        tra_script = Path(__file__).resolve().with_name("train_tra.py")
        cmd = [
            sys.executable,
            str(tra_script),
            "train",
            "--dataset",
            str(base),
            "--identity-dataset",
            str(aug),
            "--out",
            str(ckpt),
            "--max-steps",
            str(args.tra_steps),
            "--batch",
            str(args.tra_batch),
            "--accumulate",
            str(args.tra_accumulate),
            "--size",
            str(args.tra_size),
            "--min-teacher-ratio",
            str(args.tra_min_teacher_ratio),
            "--teacher-decay-steps",
            str(args.tra_teacher_decay_steps),
            "--validate-every",
            str(args.tra_validate_every),
            "--checkpoint-selection",
            str(args.tra_checkpoint_selection),
            "--identity-weight",
            str(args.tra_identity_weight),
            "--gate-weight",
            str(args.tra_gate_weight),
            "--bypass-threshold",
            str(args.tra_bypass_threshold),
            "--feature-weight",
            str(args.tra_feature_weight),
            "--feature-object-weight",
            str(args.tra_feature_object_weight),
            "--feature-magnitude-weight",
            str(args.tra_feature_magnitude_weight),
            "--detection-weight",
            str(args.tra_detection_weight),
            "--seed",
            str(args.seed),
            "--device",
            device,
        ]
        if args.detector_checkpoint:
            cmd.extend(["--detector-checkpoint", str(Path(args.detector_checkpoint).resolve())])
        cmd.append("--amp" if args.tra_amp else "--no-amp")
        if args.gan:
            cmd.append("--gan")
        subprocess.run(cmd, check=True)
        if args.stage == "tra":
            return
    if args.stage in {"adapt", "all"}:
        say(2 if args.stage == "all" else 1, total, "Exporting FOREMAN training images")
        import subprocess
        ckpt = work / "tra" / "tra.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing TRA checkpoint {ckpt}. Run --stage tra first.")
        adapted = work / args.adapt_output_name
        tra_script = Path(__file__).resolve().with_name("train_tra.py")
        export_cmd = [
            sys.executable,
            str(tra_script),
            "export",
            "--dataset",
            str(aug),
            "--checkpoint",
            str(ckpt),
            "--out",
            str(adapted),
            "--size",
            str(args.tra_size),
            "--residual-scale",
            str(args.residual_scale),
            "--seed",
            str(args.seed),
            "--device",
            device,
        ]
        if args.export_bypass_threshold is not None:
            export_cmd.extend(["--bypass-threshold", str(args.export_bypass_threshold)])
        if args.adapt_eval:
            export_cmd.append("--adapt-eval")
        subprocess.run(export_cmd, check=True)
        write_data_yaml(adapted)
        if args.stage == "adapt":
            return
    if args.stage in {"train", "all"}:
        say(3 if args.stage == "all" else 1, total, "Training YOLO detector")
        variant = args.variant
        if args.dataset_override:
            train_yolo(Path(args.dataset_override).resolve(), args, args.run_tag or variant)
        elif variant == "baseline":
            train_yolo(base, args, variant)
        elif variant == "augmented":
            train_yolo(aug, args, "augmented")
        elif variant == "foreman":
            adapted = work / "foreman_adapted"
            train_yolo(adapted, args, "foreman")
        else:
            raise ValueError(f"Unknown --variant {variant}")
        if args.stage == "all":
            say(4, total, "Full FOREMAN experiment complete")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="FOREMAN low-data ExtCon experiments")
    ap.add_argument("--stage", choices=["prepare", "tra", "adapt", "train", "all"], default="prepare")
    ap.add_argument("--data-root", default="ExtCon", help="ExtCon folder containing images/, labels/, extcon_gt.json")
    ap.add_argument("--workdir", default="runs/foreman_extcon")
    ap.add_argument("--shots", type=int, default=10, help="per-class image budget; use 0 for the full available training pool")
    ap.add_argument("--aug-repeats", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-seed", type=int, default=2028, help="fixed seed for shared validation/test partitions")
    ap.add_argument("--test-ratio", type=float, default=0.20)
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--device", default="auto", help="auto, cpu, or CUDA index")
    ap.add_argument("--tra-steps", type=int, default=2000)
    ap.add_argument("--tra-batch", type=int, default=2)
    ap.add_argument("--tra-accumulate", type=int, default=4)
    ap.add_argument("--tra-size", type=int, default=640)
    ap.add_argument("--tra-min-teacher-ratio", type=float, default=0.0)
    ap.add_argument("--tra-teacher-decay-steps", type=int, default=800)
    ap.add_argument("--tra-validate-every", type=int, default=200)
    ap.add_argument(
        "--tra-checkpoint-selection",
        choices=["validation_loss", "adapted_detector_map"],
        default="validation_loss",
        help="raw-evaluation protocol selects TRA by synthetic-pair validation loss",
    )
    ap.add_argument("--tra-identity-weight", type=float, default=0.35)
    ap.add_argument("--tra-gate-weight", type=float, default=0.05)
    ap.add_argument("--tra-bypass-threshold", type=float, default=0.10)
    ap.add_argument(
        "--export-bypass-threshold",
        type=float,
        default=None,
        help="override the checkpoint threshold only while exporting an ablation dataset",
    )
    ap.add_argument("--adapt-output-name", default="foreman_adapted")
    ap.add_argument("--residual-scale", type=float, default=0.50)
    ap.add_argument(
        "--adapt-eval",
        action="store_true",
        help="adapt validation/test images; disabled by default for raw evaluation",
    )
    ap.add_argument("--detector-checkpoint", default=None, help="frozen construction-task detector teacher")
    ap.add_argument("--tra-feature-weight", type=float, default=0.20)
    ap.add_argument("--tra-feature-object-weight", type=float, default=3.0)
    ap.add_argument("--tra-feature-magnitude-weight", type=float, default=0.25)
    ap.add_argument("--tra-detection-weight", type=float, default=0.05)
    ap.add_argument("--tra-amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--gan", action="store_true", help="also train PatchGAN discriminator during TRA pre-training")
    ap.add_argument("--model", default="yolov8n.pt", help="Ultralytics detector checkpoint")
    ap.add_argument(
        "--variant",
        choices=["baseline", "augmented", "foreman"],
        default="foreman",
    )
    ap.add_argument("--dataset-override", default=None)
    ap.add_argument("--run-tag", default=None)
    ap.add_argument("--yolo-epochs", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=0, help="0 disables early stopping for budget-matched training")
    return ap.parse_args()


if __name__ == "__main__":
    run(parse_args())
