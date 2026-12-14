"""Standardized inference benchmark for the three YOLOv8n detector variants."""

from __future__ import annotations

import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO, __version__ as ultralytics_version


VARIANTS = ("baseline", "augmented", "foreman")


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def mean_sd(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=1)) if len(array) > 1 else 0.0


def detector_info(model: YOLO, imgsz: int) -> tuple[int, float | str]:
    parameters = int(sum(parameter.numel() for parameter in model.model.parameters()))
    gflops: float | str = ""
    try:
        from ultralytics.utils.torch_utils import get_flops

        gflops = float(get_flops(model.model, imgsz=imgsz))
    except Exception:
        pass
    return parameters, gflops


def benchmark(args: argparse.Namespace) -> None:
    run_root = Path(args.run_root).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed)
    shots = int(args.shots)
    data_yaml = run_root / f"seed_{seed}" / f"shots_{shots}" / "base" / "data.yaml"
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Missing fixed benchmark dataset: {data_yaml}")

    raw_rows: list[dict[str, object]] = []
    for variant in VARIANTS:
        weights = (
            run_root / f"seed_{seed}" / "yolo_runs" /
            f"shots_{shots}_{variant}" / "weights" / "best.pt"
        )
        if not weights.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {weights}")
        model = YOLO(str(weights))
        parameters, gflops = detector_info(model, args.imgsz)
        for batch in args.batches:
            print(f"[WARMUP] variant={variant} batch={batch}", flush=True)
            model.val(
                data=str(data_yaml), split="test", imgsz=args.imgsz, batch=batch,
                device=args.device, half=args.half, plots=False, verbose=False,
                project=str(output / "yolo_val"), name=f"warmup_{variant}_b{batch}", exist_ok=True,
            )
            for repeat in range(1, args.repeats + 1):
                print(f"[BENCH] variant={variant} batch={batch} repeat={repeat}/{args.repeats}", flush=True)
                result = model.val(
                    data=str(data_yaml), split="test", imgsz=args.imgsz, batch=batch,
                    device=args.device, half=args.half, plots=False, verbose=False,
                    project=str(output / "yolo_val"), name=f"bench_{variant}_b{batch}", exist_ok=True,
                )
                speed = dict(result.speed)
                preprocess = float(speed.get("preprocess", 0.0))
                inference = float(speed.get("inference", 0.0))
                postprocess = float(speed.get("postprocess", 0.0))
                total = preprocess + inference + postprocess
                raw_rows.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "shots": shots,
                        "batch": batch,
                        "precision_mode": "FP16" if args.half else "FP32",
                        "repeat": repeat,
                        "preprocess_ms_per_image": preprocess,
                        "inference_ms_per_image": inference,
                        "postprocess_ms_per_image": postprocess,
                        "total_ms_per_image": total,
                        "end_to_end_fps": 1000.0 / total if total > 0 else "",
                        "parameters": parameters,
                        "GFLOPs": gflops,
                        "weights": str(weights),
                        "data": str(data_yaml),
                    }
                )

    fields = [
        "variant", "seed", "shots", "batch", "precision_mode", "repeat",
        "preprocess_ms_per_image", "inference_ms_per_image", "postprocess_ms_per_image",
        "total_ms_per_image", "end_to_end_fps", "parameters", "GFLOPs", "weights", "data",
    ]
    write_csv(output / "benchmark_raw.csv", raw_rows, fields)

    summary_rows: list[dict[str, object]] = []
    for variant in VARIANTS:
        for batch in args.batches:
            group = [
                row for row in raw_rows
                if row["variant"] == variant and int(row["batch"]) == int(batch)
            ]
            item: dict[str, object] = {
                "variant": variant,
                "seed": seed,
                "shots": shots,
                "batch": batch,
                "precision_mode": "FP16" if args.half else "FP32",
                "n_repeats": len(group),
                "parameters": group[0]["parameters"],
                "GFLOPs": group[0]["GFLOPs"],
            }
            for metric in (
                "preprocess_ms_per_image", "inference_ms_per_image",
                "postprocess_ms_per_image", "total_ms_per_image", "end_to_end_fps",
            ):
                mean, sd = mean_sd([float(row[metric]) for row in group])
                item[f"{metric}_mean"] = mean
                item[f"{metric}_sd"] = sd
            summary_rows.append(item)
    summary_fields = [
        "variant", "seed", "shots", "batch", "precision_mode", "n_repeats", "parameters", "GFLOPs",
        "preprocess_ms_per_image_mean", "preprocess_ms_per_image_sd",
        "inference_ms_per_image_mean", "inference_ms_per_image_sd",
        "postprocess_ms_per_image_mean", "postprocess_ms_per_image_sd",
        "total_ms_per_image_mean", "total_ms_per_image_sd",
        "end_to_end_fps_mean", "end_to_end_fps_sd",
    ]
    write_csv(output / "benchmark_summary.csv", summary_rows, summary_fields)

    environment = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "cuda_available": torch.cuda.is_available(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "ultralytics": ultralytics_version,
        "imgsz": args.imgsz,
        "batches": list(args.batches),
        "precision_mode": "FP16" if args.half else "FP32",
        "warmup_full_test_passes": 1,
        "measured_full_test_passes": args.repeats,
        "timing_source": "Ultralytics validation speed, milliseconds per image",
        "timing_scope": "preprocess + detector inference + postprocess; metric accumulation excluded",
    }
    (output / "benchmark_environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    print(f"[DONE] {output / 'benchmark_summary.csv'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", default="runs/foreman_main_10seed")
    parser.add_argument("--output", default="runs/paper_supplement_main/inference_benchmark")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shots", type=int, default=10)
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 16])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--half", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    benchmark(parse_args())
