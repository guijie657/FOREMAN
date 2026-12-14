"""Evaluate released detector checkpoints on the fixed ExtCon test split."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from foreman_pipeline import make_fewshot_split, write_data_yaml
from main_foreman import usable_device
from run_foreman_matrix import DEFAULT_SEEDS, DEFAULT_SHOTS, DEFAULT_VARIANTS, evaluate_detector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("ExtCon"))
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--workdir", type=Path, default=Path("runs/released_evaluation"))
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--shots", nargs="+", type=int, choices=DEFAULT_SHOTS, default=DEFAULT_SHOTS)
    parser.add_argument("--variants", nargs="+", choices=DEFAULT_VARIANTS, default=DEFAULT_VARIANTS)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    checkpoints = {}
    for seed in args.seeds:
        for shots in args.shots:
            for variant in args.variants:
                path = args.weights_dir / f"seed_{seed}" / "yolo_runs" / f"shots_{shots}_{variant}" / "weights" / "best.pt"
                if not path.is_file():
                    parser.error(f"Checkpoint missing. Extract the release archive first: {path}")
                checkpoints[(seed, shots, variant)] = path

    device = usable_device(args.device)
    dataset = args.workdir / "dataset"
    split = make_fewshot_split(args.data_root, dataset, shots=0, seed=42, split_seed=2028)
    counts = [len(split[key]) for key in ("train", "val", "test")]
    if counts != [329, 76, 101]:
        parser.error(f"Expected ExtCon split sizes 329/76/101, found {counts}")
    data_yaml = write_data_yaml(dataset)
    rows = []
    for (seed, shots, variant), path in checkpoints.items():
        metrics = evaluate_detector(path, data_yaml, device)
        rows.append({"seed": seed, "shots": shots, "variant": variant, "status": "ok", **metrics})
        print(f"seed={seed} K={shots} {variant}: mAP50-95={metrics['mAP50_95']:.6f}", flush=True)

    output = args.workdir / "matrix_results.csv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
