"""Run the preregistered FOREMAN low-data main experiment.

Default matrix: 10 seeds x 3 shot budgets x 3 detector variants.
Each seed/shot pair gets its own directory, so runs can be resumed safely.
The test set is used only after training to report the final metrics; model
selection remains based on the validation set through Ultralytics' best.pt.

Example:
    python run_foreman_matrix.py --data-root ExtCon --workdir runs/foreman_main_10seed \
        --device 0 --yolo-epochs 150 --tra-steps 2000 --residual-scale 0.50
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


DEFAULT_SEEDS = [42, 123, 3407, 7, 77, 314, 2024, 2025, 2026, 4096]
DEFAULT_SHOTS = [5, 10, 20]
DEFAULT_VARIANTS = ["baseline", "augmented", "foreman"]


def _parse_int_list(values: Sequence[str]) -> List[int]:
    result: List[int] = []
    for value in values:
        for token in str(value).replace(",", " ").split():
            result.append(int(token))
    if not result:
        raise ValueError("at least one integer is required")
    return result


def _run_command(command: List[str], cwd: Path, log_path: Path, dry_run: bool) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("[RUN]", " ".join(command))
    if dry_run:
        return
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        returncode = process.wait()
    if returncode != 0:
        raise RuntimeError(
            f"command failed with exit code {returncode}; see {log_path}"
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_reuse_cache(cache_root: Path, args: argparse.Namespace) -> None:
    manifest_path = cache_root / "cache_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing reuse-cache manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "protocol_version": "FOREMAN-main-v1",
        "split_seed": int(args.split_seed),
        "residual_scale": float(args.residual_scale),
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(
                f"Reuse cache mismatch for {key}: expected {value!r}, got {manifest.get(key)!r}"
            )
    hashes = manifest.get("asset_sha256")
    if not isinstance(hashes, dict) or len(hashes) != 27:
        raise ValueError("Reuse cache manifest must contain 27 authoritative asset hashes")
    for relative, expected_hash in hashes.items():
        asset = cache_root / relative
        if not asset.is_file() or asset.stat().st_size == 0:
            raise FileNotFoundError(f"Missing reuse-cache asset: {asset}")
        actual_hash = _sha256(asset)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Reuse cache checksum mismatch: {relative}; "
                f"expected {expected_hash}, got {actual_hash}"
            )


def _reuse_cached_assets(
    cache_root: Path,
    seed_root: Path,
    state_root: Path,
    seed: int,
    shots: int,
) -> None:
    cache_seed = cache_root / f"seed_{seed}"
    if not cache_seed.is_dir():
        return
    assets = {
        "baseline": (
            cache_seed / "yolo_runs" / f"shots_{shots}_baseline" / "weights" / "best.pt",
            seed_root / "yolo_runs" / f"shots_{shots}_baseline" / "weights" / "best.pt",
            state_root / "train_baseline_done.json",
        ),
        "augmented": (
            cache_seed / "yolo_runs" / f"shots_{shots}_augmented" / "weights" / "best.pt",
            seed_root / "yolo_runs" / f"shots_{shots}_augmented" / "weights" / "best.pt",
            state_root / "train_augmented_done.json",
        ),
        "tra": (
            cache_seed / f"shots_{shots}" / "tra" / "tra.pt",
            seed_root / f"shots_{shots}" / "tra" / "tra.pt",
            state_root / "tra_done.json",
        ),
    }
    for name, (source, destination, marker) in assets.items():
        if not source.is_file() or source.stat().st_size == 0:
            raise FileNotFoundError(f"Incomplete cached {name} asset: {source}")
        if not destination.is_file() or destination.stat().st_size == 0:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        if _sha256(source) != _sha256(destination):
            raise RuntimeError(f"Cached {name} checksum mismatch after copy: {destination}")
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(
            json.dumps(
                {
                    "seed": seed,
                    "shots": shots,
                    "stage": f"reuse_{name}",
                    "source": str(source.resolve()),
                    "sha256": _sha256(source),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[REUSE] seed={seed} shots={shots} asset={name}")


def _detector_train_command(
    main_script: Path,
    args: argparse.Namespace,
    seed_root: Path,
    shots: int,
    seed: int,
    variant: str,
) -> List[str]:
    return [
        sys.executable,
        str(main_script),
        "--stage",
        "train",
        "--data-root",
        str(Path(args.data_root).resolve()),
        "--workdir",
        str(seed_root),
        "--shots",
        str(shots),
        "--aug-repeats",
        str(args.aug_repeats),
        "--seed",
        str(seed),
        "--variant",
        variant,
        "--model",
        args.model,
        "--yolo-epochs",
        str(args.yolo_epochs),
        "--imgsz",
        str(args.imgsz),
        "--batch",
        str(args.batch),
        "--patience",
        str(args.patience),
        "--device",
        args.device,
    ]


def _nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _log_contains(path: Path, marker: str) -> bool:
    if not path.is_file():
        return False
    return marker in path.read_text(encoding="utf-8", errors="replace")


def _write_done_marker(path: Path, seed: int, shots: int, stage: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"seed": seed, "shots": shots, "stage": stage}),
        encoding="utf-8",
    )


def _dataset_ready(root: Path) -> bool:
    """Return true only when a prepared YOLO dataset has all three splits."""
    required = [root / "data.yaml", root / "split.json"]
    if not all(path.is_file() for path in required):
        return False
    return all(any((root / split / "images").glob("*.jpg")) for split in ("train", "val", "test"))


def _metrics_for_variant(
    run_root: Path,
    shots: int,
    variant: str,
    device: str,
) -> Dict[str, object]:
    dataset_name = {
        "baseline": "base",
        "augmented": "augmented",
        "foreman": "foreman_adapted",
    }[variant]
    dataset = run_root / f"shots_{shots}" / dataset_name
    weights = run_root / "yolo_runs" / f"shots_{shots}_{variant}" / "weights" / "best.pt"
    data_yaml = dataset / "data.yaml"
    return {
        **evaluate_detector(weights, data_yaml, device),
        "test_images": len(list((dataset / "test" / "images").glob("*.jpg"))),
        "weights": str(weights.resolve()),
        "data": str(data_yaml.resolve()),
    }


def evaluate_detector(weights: Path, data_yaml: Path, device: str) -> Dict[str, float]:
    """Evaluate a detector on the unmodified ExtCon test split."""
    from ultralytics import YOLO

    if not weights.is_file():
        raise FileNotFoundError(f"Missing detector checkpoint: {weights}")
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Missing dataset yaml: {data_yaml}")

    model = YOLO(str(weights))
    result = model.val(
        data=str(data_yaml),
        split="test",
        device=device,
        plots=False,
        verbose=False,
    )
    return {
        "precision": float(result.box.mp),
        "recall": float(result.box.mr),
        "mAP50": float(result.box.map50),
        "mAP50_95": float(result.box.map),
    }


def _verify_split_consistency(run_root: Path, shots: int, variants: Sequence[str]) -> None:
    """Ensure all compared variants use exactly the same val/test images."""
    dataset_names = ["base"]
    if "augmented" in variants or "foreman" in variants:
        dataset_names.append("augmented")
    if "foreman" in variants:
        dataset_names.append("foreman_adapted")

    reference: Dict[str, List[str]] | None = None
    for dataset_name in dataset_names:
        split_path = run_root / f"shots_{shots}" / dataset_name / "split.json"
        if not split_path.exists():
            raise FileNotFoundError(f"Missing split metadata: {split_path}")
        split = json.loads(split_path.read_text(encoding="utf-8"))
        current = {
            "val": sorted(split.get("val", [])),
            "test": sorted(split.get("test", [])),
        }
        if reference is None:
            reference = current
        elif current != reference:
            raise RuntimeError(
                f"Unfair comparison: {dataset_name} has a different val/test split "
                f"for shots={shots}"
            )


def _evaluation_split(dataset_root: Path) -> Dict[str, List[str]]:
    split_path = dataset_root / "split.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    return {
        "val": sorted(split.get("val", [])),
        "test": sorted(split.get("test", [])),
    }


def _write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    fieldnames = [
        "seed",
        "shots",
        "variant",
        "status",
        "test_images",
        "precision",
        "recall",
        "mAP50",
        "mAP50_95",
        "weights",
        "data",
        "error",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_aggregate(path: Path, rows: List[Dict[str, object]]) -> None:
    numeric = ["precision", "recall", "mAP50", "mAP50_95"]
    grouped: Dict[tuple, List[Dict[str, object]]] = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        key = (int(row["shots"]), str(row["variant"]))
        grouped.setdefault(key, []).append(row)

    aggregate: List[Dict[str, object]] = []
    reference_candidates = ["baseline", "augmented"]
    present_variants = {str(row.get("variant")) for row in rows}
    reference_variants = [name for name in reference_candidates if name in present_variants]
    reference_values = {
        reference: {
            (int(row["seed"]), int(row["shots"])): float(row["mAP50_95"])
            for row in rows
            if row.get("status") == "ok" and row.get("variant") == reference
        }
        for reference in reference_variants
    }
    t_critical_95 = {
        1: 12.706,
        2: 4.303,
        3: 3.182,
        4: 2.776,
        5: 2.571,
        6: 2.447,
        7: 2.365,
        8: 2.306,
        9: 2.262,
    }
    for (shots, variant), group in sorted(grouped.items()):
        item: Dict[str, object] = {
            "shots": shots,
            "variant": variant,
            "n_seeds": len(group),
        }
        for metric in numeric:
            values = [float(row[metric]) for row in group]
            mean = sum(values) / len(values)
            variance = (
                sum((value - mean) ** 2 for value in values) / (len(values) - 1)
                if len(values) > 1
                else 0.0
            )
            item[f"{metric}_mean"] = mean
            item[f"{metric}_std"] = variance**0.5
        for reference in reference_variants:
            by_key = reference_values[reference]
            paired_deltas = [
                float(row["mAP50_95"]) - by_key[(int(row["seed"]), shots)]
                for row in group
                if (int(row["seed"]), shots) in by_key
            ]
            if not paired_deltas:
                continue
            delta_mean = sum(paired_deltas) / len(paired_deltas)
            delta_variance = (
                sum((value - delta_mean) ** 2 for value in paired_deltas) / (len(paired_deltas) - 1)
                if len(paired_deltas) > 1
                else 0.0
            )
            delta_std = delta_variance**0.5
            critical = t_critical_95.get(len(paired_deltas) - 1, 1.96)
            halfwidth = critical * delta_std / math.sqrt(len(paired_deltas))
            item.update(
                {
                    f"paired_n_vs_{reference}": len(paired_deltas),
                    f"mAP50_95_delta_vs_{reference}_mean": delta_mean,
                    f"mAP50_95_delta_vs_{reference}_std": delta_std,
                    f"mAP50_95_delta_vs_{reference}_ci95_low": delta_mean - halfwidth,
                    f"mAP50_95_delta_vs_{reference}_ci95_high": delta_mean + halfwidth,
                }
            )
            if reference == "baseline":
                item["paired_n"] = len(paired_deltas)
                item["mAP50_95_delta_ci95_low"] = delta_mean - halfwidth
                item["mAP50_95_delta_ci95_high"] = delta_mean + halfwidth
        aggregate.append(item)
    path.write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    csv_path = path.with_suffix(".csv")
    fieldnames = ["shots", "variant", "n_seeds"]
    for metric in numeric:
        fieldnames.extend([f"{metric}_mean", f"{metric}_std"])
    fieldnames.extend(["paired_n", "mAP50_95_delta_ci95_low", "mAP50_95_delta_ci95_high"])
    for reference in reference_variants:
        fieldnames.extend(
            [
                f"paired_n_vs_{reference}",
                f"mAP50_95_delta_vs_{reference}_mean",
                f"mAP50_95_delta_vs_{reference}_std",
                f"mAP50_95_delta_vs_{reference}_ci95_low",
                f"mAP50_95_delta_vs_{reference}_ci95_high",
            ]
        )
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        if aggregate:
            writer.writerows(aggregate)


def run_matrix(args: argparse.Namespace) -> int:
    project_root = Path(__file__).resolve().parent
    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    seeds = _parse_int_list(args.seeds)
    shots_list = _parse_int_list(args.shots)
    if len(seeds) != len(set(seeds)) or len(shots_list) != len(set(shots_list)):
        raise ValueError("--seeds and --shots must not contain duplicate values")
    if any(shots <= 0 for shots in shots_list):
        raise ValueError("matrix shot budgets must be positive integers")
    if args.aug_repeats != 1:
        raise ValueError("v6.1 requires --aug-repeats 1 so every source has exactly three views")
    variants = list(args.variants)
    invalid = set(variants) - set(DEFAULT_VARIANTS)
    if invalid:
        raise ValueError(f"unsupported variants: {sorted(invalid)}")
    if not 0.0 <= args.residual_scale <= 1.0:
        raise ValueError("--residual-scale must be in [0, 1]")
    reuse_cache = Path(args.reuse_cache).resolve() if args.reuse_cache else None
    if reuse_cache is not None:
        _validate_reuse_cache(reuse_cache, args)

    config = {
        "protocol_version": "FOREMAN-main-v1",
        "method_name": "FOREMAN",
        "adapter_name": "Teacher-Routed Adapter (TRA)",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_root": str(Path(args.data_root).resolve()),
        "workdir": str(workdir),
        "seeds": seeds,
        "shots": shots_list,
        "variants": variants,
        "split_seed": args.split_seed,
        "aug_repeats": args.aug_repeats,
        "views_per_source": 1 + 2 * args.aug_repeats,
        "data_branches": ["original", "structural", "degradation"],
        "residual_scale": args.residual_scale,
        "tra_steps": args.tra_steps,
        "tra_batch": args.tra_batch,
        "tra_accumulate": args.tra_accumulate,
        "tra_size": args.tra_size,
        "tra_amp": args.tra_amp,
        "tra_min_teacher_ratio": args.tra_min_teacher_ratio,
        "tra_teacher_decay_steps": args.tra_teacher_decay_steps,
        "tra_validate_every": args.tra_validate_every,
        "tra_checkpoint_selection": "synthetic_pair_validation_loss",
        "tra_identity_weight": args.tra_identity_weight,
        "tra_gate_weight": args.tra_gate_weight,
        "tra_bypass_threshold": args.tra_bypass_threshold,
        "tra_feature_weight": args.tra_feature_weight,
        "tra_feature_object_weight": args.tra_feature_object_weight,
        "tra_feature_magnitude_weight": args.tra_feature_magnitude_weight,
        "tra_detection_weight": args.tra_detection_weight,
        "yolo_epochs": args.yolo_epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "patience": args.patience,
        "yolo_augmentation": {
            "degrees": 5.0,
            "translate": 0.05,
            "scale": 0.10,
            "mosaic": 0.0,
            "mixup": 0.0,
            "cutmix": 0.0,
            "copy_paste": 0.0,
        },
        "model": args.model,
        "device": args.device,
        "reuse_cache": str(reuse_cache) if reuse_cache is not None else None,
        "primary_endpoint": "mAP50_95",
        "primary_comparison": "foreman_vs_augmented_overall_seed_mean",
    }
    (workdir / "matrix_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    rows: List[Dict[str, object]] = []
    main_script = project_root / "main_foreman.py"
    fixed_evaluation_split: Dict[str, List[str]] | None = None
    for seed in seeds:
        seed_root = workdir / f"seed_{seed}"
        for shots in shots_list:
            state_root = seed_root / "matrix_state" / f"shots_{shots}"
            marker = state_root / "prepare_done.json"
            base_root = seed_root / f"shots_{shots}" / "base"
            augmented_root = seed_root / f"shots_{shots}" / "augmented"
            adapted_root = seed_root / f"shots_{shots}" / "foreman_adapted"
            baseline_weight_path = (
                seed_root / "yolo_runs" / f"shots_{shots}_baseline" / "weights" / "best.pt"
            )
            if (
                not marker.exists()
                or not _dataset_ready(base_root)
                or not _dataset_ready(augmented_root)
            ):
                command = [
                    sys.executable,
                    str(main_script),
                    "--stage",
                    "prepare",
                    "--data-root",
                    str(Path(args.data_root).resolve()),
                    "--workdir",
                    str(seed_root),
                    "--shots",
                    str(shots),
                    "--aug-repeats",
                    str(args.aug_repeats),
                    "--seed",
                    str(seed),
                    "--split-seed",
                    str(args.split_seed),
                    "--device",
                    args.device,
                ]
                _run_command(command, project_root, state_root / "prepare.log", args.dry_run)
                if not args.dry_run:
                    marker.parent.mkdir(parents=True, exist_ok=True)
                    marker.write_text(
                        json.dumps({"seed": seed, "shots": shots, "split_seed": args.split_seed}),
                        encoding="utf-8",
                    )

            if not args.dry_run and reuse_cache is not None:
                _reuse_cached_assets(reuse_cache, seed_root, state_root, seed, shots)

            if not args.dry_run:
                current_evaluation_split = _evaluation_split(base_root)
                if fixed_evaluation_split is None:
                    fixed_evaluation_split = current_evaluation_split
                elif current_evaluation_split != fixed_evaluation_split:
                    raise RuntimeError(
                        "Unfair matrix: validation/test images changed across seed or shot runs. "
                        "Use one fixed --split-seed and a fresh workdir."
                    )

            tra_error = ""
            baseline_pretrained_for_teacher = False
            if "foreman" in variants:
                baseline_marker = state_root / "train_baseline_done.json"
                baseline_log = state_root / "train_baseline.log"
                if not baseline_marker.exists() or not _nonempty_file(baseline_weight_path):
                    command = _detector_train_command(
                        main_script,
                        args,
                        seed_root,
                        shots,
                        seed,
                        "baseline",
                    )
                    try:
                        _run_command(
                            command,
                            project_root,
                            baseline_log,
                            args.dry_run,
                        )
                        baseline_pretrained_for_teacher = True
                        if not args.dry_run and _nonempty_file(baseline_weight_path):
                            _write_done_marker(baseline_marker, seed, shots, "train_baseline")
                    except Exception as exc:
                        completed_at_teardown = _nonempty_file(baseline_weight_path) and _log_contains(
                            baseline_log,
                            "[TRAIN] Finished baseline.",
                        )
                        if completed_at_teardown:
                            print(f"[WARN] baseline exited during teardown after completing training: {exc}")
                            _write_done_marker(baseline_marker, seed, shots, "train_baseline")
                        else:
                            tra_error = f"baseline teacher training failed: {exc}"
                    if not args.dry_run and (
                        not baseline_marker.exists() or not _nonempty_file(baseline_weight_path)
                    ):
                        tra_error = tra_error or f"Incomplete baseline teacher: {baseline_weight_path}"
                tra_ckpt = seed_root / f"shots_{shots}" / "tra" / "tra.pt"
                tra_marker = state_root / "tra_done.json"
                tra_log = state_root / "tra.log"
                if not tra_error and (not tra_marker.exists() or not _nonempty_file(tra_ckpt)):
                    command = [
                        sys.executable,
                        str(main_script),
                        "--stage",
                        "tra",
                        "--data-root",
                        str(Path(args.data_root).resolve()),
                        "--workdir",
                        str(seed_root),
                        "--shots",
                        str(shots),
                        "--seed",
                        str(seed),
                        "--tra-steps",
                        str(args.tra_steps),
                        "--tra-batch",
                        str(args.tra_batch),
                        "--tra-accumulate",
                        str(args.tra_accumulate),
                        "--tra-size",
                        str(args.tra_size),
                        "--tra-min-teacher-ratio",
                        str(args.tra_min_teacher_ratio),
                        "--tra-teacher-decay-steps",
                        str(args.tra_teacher_decay_steps),
                        "--tra-validate-every",
                        str(args.tra_validate_every),
                        "--tra-identity-weight",
                        str(args.tra_identity_weight),
                        "--tra-gate-weight",
                        str(args.tra_gate_weight),
                        "--tra-bypass-threshold",
                        str(args.tra_bypass_threshold),
                        "--detector-checkpoint",
                        str(baseline_weight_path),
                        "--tra-feature-weight",
                        str(args.tra_feature_weight),
                        "--tra-feature-object-weight",
                        str(args.tra_feature_object_weight),
                        "--tra-feature-magnitude-weight",
                        str(args.tra_feature_magnitude_weight),
                        "--tra-detection-weight",
                        str(args.tra_detection_weight),
                        "--device",
                        args.device,
                    ]
                    command.append("--tra-amp" if args.tra_amp else "--no-tra-amp")
                    try:
                        _run_command(command, project_root, tra_log, args.dry_run)
                    except Exception as exc:
                        completed_at_teardown = _nonempty_file(tra_ckpt) and _log_contains(
                            tra_log,
                            "[STEP 3/3] TRA pre-training complete.",
                        )
                        if completed_at_teardown:
                            print(f"[WARN] TRA exited during teardown after completing training: {exc}")
                        else:
                            tra_error = str(exc)
                    if not args.dry_run and not tra_error and _nonempty_file(tra_ckpt):
                        _write_done_marker(tra_marker, seed, shots, "tra")

                adapt_marker = state_root / "adapt_done.json"
                adapt_log = state_root / "adapt.log"
                if not tra_error and (not adapt_marker.exists() or not _dataset_ready(adapted_root)):
                    command = [
                        sys.executable,
                        str(main_script),
                        "--stage",
                        "adapt",
                        "--data-root",
                        str(Path(args.data_root).resolve()),
                        "--workdir",
                        str(seed_root),
                        "--shots",
                        str(shots),
                        "--seed",
                        str(seed),
                        "--tra-size",
                        str(args.tra_size),
                        "--residual-scale",
                        str(args.residual_scale),
                        "--device",
                        args.device,
                    ]
                    try:
                        _run_command(command, project_root, adapt_log, args.dry_run)
                    except Exception as exc:
                        completed_at_teardown = _dataset_ready(adapted_root) and _log_contains(
                            adapt_log,
                            "[STEP 3/3] Use the exported folder as the YOLO training dataset.",
                        )
                        if completed_at_teardown:
                            print(f"[WARN] FOREMAN export exited during teardown after completing export: {exc}")
                        else:
                            tra_error = str(exc)
                    if not args.dry_run and not tra_error and _dataset_ready(adapted_root):
                        _write_done_marker(adapt_marker, seed, shots, "adapt")

            if not args.dry_run:
                checked_variants = [
                    variant
                    for variant in variants
                    if variant != "foreman" or _dataset_ready(adapted_root)
                ]
                _verify_split_consistency(seed_root, shots, checked_variants)

            for variant in variants:
                result_row: Dict[str, object] = {
                    "seed": seed,
                    "shots": shots,
                    "variant": variant,
                    "status": "pending",
                    "error": "",
                }
                run_dir = seed_root / "yolo_runs" / f"shots_{shots}_{variant}"
                weight_path = run_dir / "weights" / "best.pt"
                train_marker = state_root / f"train_{variant}_done.json"
                train_log = state_root / f"train_{variant}.log"
                if not args.dry_run and variant == "foreman" and (
                    tra_error or not _dataset_ready(adapted_root)
                ):
                    result_row["status"] = "failed"
                    result_row["error"] = tra_error or f"Missing FOREMAN dataset: {adapted_root}"
                    rows.append(result_row)
                    _write_csv(workdir / "matrix_results.csv", rows)
                    print(f"[RESULT] seed={seed} shots={shots} variant={variant} status=failed")
                    if args.fail_fast:
                        raise RuntimeError(result_row["error"])
                    continue
                skip_dry_run_duplicate = (
                    args.dry_run
                    and variant == "baseline"
                    and baseline_pretrained_for_teacher
                )
                training_complete = train_marker.exists() and _nonempty_file(weight_path)
                if not training_complete and not skip_dry_run_duplicate:
                    command = _detector_train_command(
                        main_script,
                        args,
                        seed_root,
                        shots,
                        seed,
                        variant,
                    )
                    try:
                        _run_command(command, project_root, train_log, args.dry_run)
                        if not args.dry_run and _nonempty_file(weight_path):
                            _write_done_marker(train_marker, seed, shots, f"train_{variant}")
                    except Exception as exc:
                        completed_at_teardown = _nonempty_file(weight_path) and _log_contains(
                            train_log,
                            f"[TRAIN] Finished {variant}.",
                        )
                        if completed_at_teardown:
                            print(f"[WARN] {variant} exited during teardown after completing training: {exc}")
                            _write_done_marker(train_marker, seed, shots, f"train_{variant}")
                        else:
                            result_row["status"] = "failed"
                            result_row["error"] = str(exc)
                            rows.append(result_row)
                            _write_csv(workdir / "matrix_results.csv", rows)
                            if args.fail_fast:
                                raise
                            continue

                if args.dry_run:
                    result_row["status"] = "dry_run"
                else:
                    try:
                        from main_foreman import usable_device

                        eval_device = usable_device(args.device)
                        result_row.update(_metrics_for_variant(seed_root, shots, variant, eval_device))
                        result_row["status"] = "ok"
                    except Exception as exc:
                        result_row["status"] = "failed"
                        result_row["error"] = str(exc)
                        if args.fail_fast:
                            raise
                rows.append(result_row)
                _write_csv(workdir / "matrix_results.csv", rows)
                print(
                    f"[RESULT] seed={seed} shots={shots} variant={variant} "
                    f"status={result_row['status']} "
                    f"mAP50-95={result_row.get('mAP50_95', 'NA')}"
                )

    _write_csv(workdir / "matrix_results.csv", rows)
    _write_aggregate(workdir / "matrix_aggregate.json", rows)
    print(f"[DONE] detailed results: {workdir / 'matrix_results.csv'}")
    print(f"[DONE] mean/std summary: {workdir / 'matrix_aggregate.csv'}")
    return 0 if all(row.get("status") in {"ok", "dry_run"} for row in rows) else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the 10-seed FOREMAN main comparison")
    parser.add_argument("--data-root", default="ExtCon")
    parser.add_argument("--workdir", default="runs/matrix")
    parser.add_argument("--seeds", nargs="+", default=[str(x) for x in DEFAULT_SEEDS])
    parser.add_argument("--shots", nargs="+", default=[str(x) for x in DEFAULT_SHOTS])
    parser.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS, choices=DEFAULT_VARIANTS)
    parser.add_argument("--split-seed", type=int, default=2028)
    parser.add_argument("--aug-repeats", type=int, default=1)
    parser.add_argument("--residual-scale", type=float, default=0.50)
    parser.add_argument("--tra-steps", type=int, default=2000)
    parser.add_argument("--tra-batch", type=int, default=2)
    parser.add_argument("--tra-accumulate", type=int, default=4)
    parser.add_argument("--tra-size", type=int, default=640)
    parser.add_argument("--tra-amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tra-min-teacher-ratio", type=float, default=0.0)
    parser.add_argument("--tra-teacher-decay-steps", type=int, default=800)
    parser.add_argument("--tra-validate-every", type=int, default=200)
    parser.add_argument("--tra-identity-weight", type=float, default=0.35)
    parser.add_argument("--tra-gate-weight", type=float, default=0.05)
    parser.add_argument("--tra-bypass-threshold", type=float, default=0.10)
    parser.add_argument("--tra-feature-weight", type=float, default=0.20)
    parser.add_argument("--tra-feature-object-weight", type=float, default=3.0)
    parser.add_argument("--tra-feature-magnitude-weight", type=float, default=0.25)
    parser.add_argument("--tra-detection-weight", type=float, default=0.05)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--yolo-epochs", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reuse-cache", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_matrix(parse_args()))
