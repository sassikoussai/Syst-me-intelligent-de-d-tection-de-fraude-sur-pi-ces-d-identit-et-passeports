"""
Fine-tuning runner for YOLOv8n with experiment versions v2, v3, v4.

This script continues training from an existing checkpoint (best.pt),
which is transfer learning / fine-tuning.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
YOLO_ROOT = PROJECT_ROOT / "yolo_dataset"
RUNS_ROOT = PROJECT_ROOT / "runs"

BASE_WEIGHTS = RUNS_ROOT / "fantasyid_yolov8n" / "weights" / "best.pt"
BASE_DATA_YAML = YOLO_ROOT / "dataset.yaml"
RUNTIME_DATA_YAML = YOLO_ROOT / "dataset_runtime.yaml"


VERSION_CONFIGS = {
    "v2": {
        "name": "fantasyid_yolov8n_v2",
        "epochs": 60,
        "imgsz": 640,
        "batch": 8,
        "lr0": 0.005,
        "patience": 20,
    },
    "v3": {
        "name": "fantasyid_yolov8n_v3",
        "epochs": 80,
        "imgsz": 768,
        "batch": 4,
        "lr0": 0.003,
        "patience": 25,
    },
    "v4": {
        "name": "fantasyid_yolov8n_v4",
        "epochs": 100,
        "imgsz": 768,
        "batch": 4,
        "lr0": 0.002,
        "patience": 30,
    },
}


def safe_print(msg: str) -> None:
    try:
        print(msg)
    except UnicodeEncodeError:
        print(msg.encode("ascii", errors="replace").decode("ascii"))


def prepare_runtime_dataset_yaml() -> Path:
    """Ensure YOLO dataset yaml uses local absolute path and valid val split."""
    source = RUNTIME_DATA_YAML if RUNTIME_DATA_YAML.exists() else BASE_DATA_YAML
    if not source.exists():
        raise FileNotFoundError(f"Dataset yaml not found: {source}")

    with source.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg = dict(cfg)
    cfg["path"] = str(YOLO_ROOT)
    cfg["train"] = "images/train"
    val_dir = YOLO_ROOT / "images" / "val"
    has_val_images = val_dir.exists() and any(val_dir.rglob("*.jpg"))
    if has_val_images:
        cfg["val"] = "images/val"
    else:
        cfg["val"] = "images/test"
    cfg["test"] = "images/test"

    out = YOLO_ROOT / "dataset_runtime.yaml"
    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO versions v2/v3/v4.")
    parser.add_argument("--version", choices=sorted(VERSION_CONFIGS.keys()), required=True)
    args = parser.parse_args()

    if not BASE_WEIGHTS.exists():
        raise FileNotFoundError(f"Base weights not found: {BASE_WEIGHTS}")

    runtime_yaml = prepare_runtime_dataset_yaml()
    cfg = VERSION_CONFIGS[args.version]
    device = 0 if torch.cuda.is_available() else "cpu"

    safe_print("=" * 80)
    safe_print(f"Starting fine-tuning {args.version}")
    safe_print(f"Base weights: {BASE_WEIGHTS}")
    safe_print(f"Data yaml: {runtime_yaml}")
    safe_print(f"Run name: {cfg['name']}")
    safe_print(f"epochs={cfg['epochs']} imgsz={cfg['imgsz']} batch={cfg['batch']} lr0={cfg['lr0']}")
    safe_print(f"device={device}")
    safe_print("=" * 80)

    model = YOLO(str(BASE_WEIGHTS))
    model.train(
        data=str(runtime_yaml),
        epochs=cfg["epochs"],
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        lr0=cfg["lr0"],
        patience=cfg["patience"],
        workers=2,
        save=True,
        project=str(RUNS_ROOT),
        name=cfg["name"],
        exist_ok=True,
        device=device,
    )

    best = RUNS_ROOT / cfg["name"] / "weights" / "best.pt"
    safe_print(f"[DONE] {args.version} complete. Best weights: {best}")


if __name__ == "__main__":
    main()
