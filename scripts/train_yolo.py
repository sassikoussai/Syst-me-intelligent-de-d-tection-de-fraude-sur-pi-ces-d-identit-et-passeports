"""
STEP 5 - Train YOLOv8 model for FantasyID.

PART A - Beginner explanation:

1) Transfer Learning:
   We start from a pretrained model file called "yolov8n.pt" instead of
   training from scratch. This is called transfer learning. The model already
   knows useful visual features (edges, textures, shapes), and we fine-tune it
   for our two classes:
     - face_manipulation
     - text_manipulation

2) Epoch:
   One epoch means one complete pass over the whole training dataset.
   Example: epochs=50 means the model sees the full training set 50 times.

3) Batch size:
   Batch size is how many images are processed at once before one gradient
   update. Your GPU is GTX 1650 (4GB VRAM), so we use a small batch (8)
   to reduce memory usage and avoid out-of-memory crashes.

4) Image size:
   imgsz=640 means images are resized to 640x640 during training.
   640 is a common YOLO standard that balances speed and accuracy.

5) What the model learns:
   The detector learns to localize (draw boxes around) and classify:
     - class 0: face_manipulation
     - class 1: text_manipulation
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib.pyplot as plt
import pandas as pd
import torch
from ultralytics import YOLO
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
YOLO_DATASET_LOCAL = PROJECT_ROOT / "yolo_dataset"
RUNS_LOCAL = PROJECT_ROOT / "runs"

# PART B - Exact requested training configuration.
TRAIN_CFG: Dict[str, object] = {
    "model": "yolov8n.pt",                  # nano model (lightest)
    "data": "/yolo_dataset/dataset.yaml",   # requested path format
    "epochs": 50,
    "batch": 8,                             # for 4GB VRAM
    "imgsz": 640,
    "device": 0,                            # GPU index 0
    "workers": 2,
    "patience": 15,
    "save": True,
    "project": "/runs/",
    "name": "fantasyid_yolov8n",
    "exist_ok": True,
}


def safe_print(message: str) -> None:
    """Print safely on consoles with limited unicode support."""
    try:
        print(message)
    except UnicodeEncodeError:
        print(message.encode("ascii", errors="replace").decode("ascii"))


def resolve_data_path() -> Path:
    """
    Convert requested '/yolo_dataset/dataset.yaml' to local project path if needed.
    This keeps the requested config value while still working on Windows paths.
    """
    requested = Path(str(TRAIN_CFG["data"]))
    if requested.exists():
        return requested
    return YOLO_DATASET_LOCAL / "dataset.yaml"


def prepare_runtime_dataset_yaml(source_yaml: Path) -> Path:
    """
    Create a training-time YAML with paths that definitely exist on this machine.
    This avoids issues from absolute '/yolo_dataset' on Windows and missing val split.
    """
    with source_yaml.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    runtime_config = dict(config)
    runtime_config["path"] = str(YOLO_DATASET_LOCAL)
    runtime_config["train"] = "images/train"

    val_dir = YOLO_DATASET_LOCAL / "images" / "val"
    test_dir = YOLO_DATASET_LOCAL / "images" / "test"
    if val_dir.exists() and any(val_dir.rglob("*")):
        runtime_config["val"] = "images/val"
    else:
        # If val split is missing in mini dataset, use test for validation.
        runtime_config["val"] = "images/test"
        safe_print("[WARN] Validation split missing. Using test split as validation during training.")

    runtime_yaml_path = YOLO_DATASET_LOCAL / "dataset_runtime.yaml"
    with runtime_yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(runtime_config, f, sort_keys=False, allow_unicode=True)
    return runtime_yaml_path


def resolve_project_path() -> Path:
    """
    Convert requested '/runs/' to local project path if needed.
    """
    requested = Path(str(TRAIN_CFG["project"]))
    if requested.exists():
        return requested
    return RUNS_LOCAL


def print_training_summary(device_for_training: object, data_path: Path, project_path: Path) -> None:
    """Print user-friendly training configuration."""
    safe_print("=" * 80)
    safe_print("Training Configuration Summary")
    safe_print("=" * 80)
    safe_print(f"Model:       {TRAIN_CFG['model']}")
    safe_print(f"Data:        {data_path}")
    safe_print(f"Epochs:      {TRAIN_CFG['epochs']}")
    safe_print(f"Batch:       {TRAIN_CFG['batch']}")
    safe_print(f"Image size:  {TRAIN_CFG['imgsz']}")
    safe_print(f"Device:      {device_for_training}")
    safe_print(f"Workers:     {TRAIN_CFG['workers']}")
    safe_print(f"Patience:    {TRAIN_CFG['patience']}")
    safe_print(f"Project:     {project_path}")
    safe_print(f"Run name:    {TRAIN_CFG['name']}")
    safe_print("=" * 80)


def estimate_training_time() -> None:
    """
    Print a rough estimate for GTX 1650.
    Actual time depends on image count, augmentations, and disk speed.
    """
    safe_print("Estimated training time on GTX 1650 (4GB, yolov8n, batch=8, 50 epochs):")
    safe_print("- Roughly ~20 to 60 minutes for this mini dataset.")
    safe_print("- Could be shorter or longer depending on current system load.")


def detect_device() -> object:
    """
    PART C:
    - Use GPU if available
    - Otherwise fallback to CPU with warning
    """
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        safe_print(f"[INFO] GPU detected: {gpu_name}")
        return 0

    safe_print("[WARN] CUDA GPU not available. Falling back to CPU (training will be slower).")
    return "cpu"


def plot_training_curves(results_csv: Path, output_path: Path) -> None:
    """
    PART D:
    Plot:
      - train/val loss over epochs
      - mAP over epochs
    Save to notebooks/training_curves.png
    """
    if not results_csv.exists():
        safe_print(f"[WARN] results.csv not found: {results_csv}")
        return

    df = pd.read_csv(results_csv)
    # Clean column names because ultralytics CSV headers can include spaces.
    df.columns = [c.strip() for c in df.columns]

    def find_col(candidates: List[str]) -> str | None:
        for candidate in candidates:
            if candidate in df.columns:
                return candidate
        return None

    epoch_col = find_col(["epoch"])

    train_box_col = find_col(["train/box_loss"])
    train_cls_col = find_col(["train/cls_loss"])
    train_dfl_col = find_col(["train/dfl_loss"])

    val_box_col = find_col(["val/box_loss"])
    val_cls_col = find_col(["val/cls_loss"])
    val_dfl_col = find_col(["val/dfl_loss"])

    map50_col = find_col(["metrics/mAP50(B)"])
    map5095_col = find_col(["metrics/mAP50-95(B)"])

    if epoch_col is None:
        safe_print("[WARN] 'epoch' column not found in results.csv.")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot losses.
    if train_box_col:
        axes[0].plot(df[epoch_col], df[train_box_col], label="train/box_loss")
    if train_cls_col:
        axes[0].plot(df[epoch_col], df[train_cls_col], label="train/cls_loss")
    if train_dfl_col:
        axes[0].plot(df[epoch_col], df[train_dfl_col], label="train/dfl_loss")
    if val_box_col:
        axes[0].plot(df[epoch_col], df[val_box_col], "--", label="val/box_loss")
    if val_cls_col:
        axes[0].plot(df[epoch_col], df[val_cls_col], "--", label="val/cls_loss")
    if val_dfl_col:
        axes[0].plot(df[epoch_col], df[val_dfl_col], "--", label="val/dfl_loss")
    axes[0].set_title("Loss over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot mAP.
    if map50_col:
        axes[1].plot(df[epoch_col], df[map50_col], label="mAP50")
    if map5095_col:
        axes[1].plot(df[epoch_col], df[map5095_col], label="mAP50-95")
    axes[1].set_title("mAP over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mAP")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    safe_print(f"[OK] Saved training curves: {output_path}")


def run_quick_test(best_weights: Path) -> None:
    """
    PART E:
    Run inference on 3 random test images and save a visualization grid.
    """
    test_dir = YOLO_DATASET_LOCAL / "images" / "test"
    if not best_weights.exists():
        safe_print(f"[WARN] Best weights not found, skip quick test: {best_weights}")
        return
    if not test_dir.exists():
        safe_print(f"[WARN] Test images folder not found, skip quick test: {test_dir}")
        return

    image_paths = [p for p in test_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
    if not image_paths:
        safe_print("[WARN] No test images available for quick inference.")
        return

    sample_count = min(3, len(image_paths))
    samples = image_paths[:sample_count]

    model = YOLO(str(best_weights))
    predictions = model.predict(
        source=[str(p) for p in samples],
        conf=0.25,
        iou=0.5,
        verbose=False,
    )

    fig, axes = plt.subplots(1, sample_count, figsize=(6 * sample_count, 6))
    if sample_count == 1:
        axes = [axes]

    for ax, image_path, result in zip(axes, samples, predictions):
        # Ultralytics returns plotted image in BGR; convert to RGB for matplotlib.
        plotted_bgr = result.plot()
        plotted_rgb = cv2.cvtColor(plotted_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(plotted_rgb)
        ax.set_title(image_path.name)
        ax.axis("off")

    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = NOTEBOOKS_DIR / "quick_test_predictions.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    safe_print(f"[OK] Saved quick test predictions: {out_path}")


def main() -> None:
    device_for_training = detect_device()
    data_path = resolve_data_path()
    project_path = resolve_project_path()

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_path}")
    runtime_data_path = prepare_runtime_dataset_yaml(data_path)

    print_training_summary(device_for_training, runtime_data_path, project_path)
    estimate_training_time()

    answer = input("Ready to train? (y/n): ").strip().lower()
    if answer != "y":
        safe_print("Training cancelled by user.")
        return

    model = YOLO(str(TRAIN_CFG["model"]))
    safe_print("\n[INFO] Starting training...")

    # Use exact requested hyperparameters, with resolved local paths.
    model.train(
        data=str(runtime_data_path),
        epochs=int(TRAIN_CFG["epochs"]),
        batch=int(TRAIN_CFG["batch"]),
        imgsz=int(TRAIN_CFG["imgsz"]),
        device=device_for_training,
        workers=int(TRAIN_CFG["workers"]),
        patience=int(TRAIN_CFG["patience"]),
        save=bool(TRAIN_CFG["save"]),
        project=str(project_path),
        name=str(TRAIN_CFG["name"]),
        exist_ok=bool(TRAIN_CFG["exist_ok"]),
    )

    run_dir = project_path / str(TRAIN_CFG["name"])
    best_weights = run_dir / "weights" / "best.pt"
    results_csv = run_dir / "results.csv"

    safe_print("\n[INFO] Training finished.")
    safe_print(f"Results folder: {run_dir}")
    safe_print(f"Best model weights: {best_weights}")

    curves_path = NOTEBOOKS_DIR / "training_curves.png"
    plot_training_curves(results_csv=results_csv, output_path=curves_path)
    run_quick_test(best_weights=best_weights)


if __name__ == "__main__":
    main()
