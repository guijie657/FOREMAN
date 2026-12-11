# FOREMAN

FOREMAN is a training-stage image-adaptation framework for object detection with limited annotations. A frozen detector supervises a Teacher-Routed Adapter (TRA), which corrects synthetically degraded training views offline. The deployed YOLOv8n detector processes input images directly.

## Main experiment

The main ExtCon experiment compares three training schemes across ten random seeds and three per-class image budgets (K = 5, 10, and 20):

- **YOLOv8n** trains on original images only.
- **Augmented** trains on original, structural, and unadapted degraded views.
- **FOREMAN** trains on original, structural, and TRA-adapted views.

At K = 10, mean mAP50–95 across ten seeds was 8.40% for YOLOv8n, 8.59% for Augmented, and 9.67% for FOREMAN.

## Dataset

This repository does not redistribute ExtCon. Obtain the dataset from the [ExtCon project](https://github.com/dyxm/ExtCon), then place the annotation file and original images in this layout:

    ExtCon/
      extcon_gt.json
      images/

The experiment uses 506 images from 13 construction-object categories, with a shared 76-image validation split and a shared 101-image test split.

## Requirements

The main experiments used Python 3.12, PyTorch 2.5.1 with CUDA 12.4, torchvision 0.20.1, and Ultralytics 8.4.9. A CUDA-capable GPU is recommended for training.

Install PyTorch and torchvision, then install the remaining dependencies:

    python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
    python -m pip install -r requirements.txt

## Run the main experiment

From the repository root:

    python run_foreman_matrix.py --data-root ExtCon --workdir runs/main --seeds 42 123 3407 7 77 314 2024 2025 2026 4096 --shots 5 10 20 --variants baseline augmented foreman --split-seed 2028 --device 0 --batch 4 --yolo-epochs 150 --imgsz 640 --tra-steps 2000 --tra-batch 2 --tra-accumulate 4 --tra-size 640 --residual-scale 0.50 --fail-fast
    python run_statistics.py --results runs/main/matrix_results.csv

The runner prepares the shared splits and training views, trains TRA and the detectors, and evaluates each trained detector on the fixed test split. The statistics script summarizes the results across seeds and computes paired confidence intervals.

## Pretrained checkpoints

Download `foreman-extcon-weights.zip` from this repository's **Releases** section and extract it into the repository root. The archive contains the main-experiment detector and TRA checkpoints.

To evaluate the three K = 10 checkpoints for seed 42:

    python evaluate_checkpoints.py --data-root ExtCon --weights-dir weights --workdir runs/evaluation --device 0 --seeds 42 --shots 10

The ExtCon dataset must be available locally for evaluation.

## License

Code in this repository is distributed under the license in [LICENSE](LICENSE).
