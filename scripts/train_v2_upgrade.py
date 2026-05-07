"""
Upgrade v2 model with stronger training settings.

Requested settings:
- imgsz=768
- epochs=100
- batch=4 (safe for 4GB VRAM; user said 4/8)
"""

from __future__ import annotations

from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
YOLO_ROOT = PROJECT_ROOT / "yolo_dataset"
RUNS_ROOT = PROJECT_ROOT / "runs"

BASE_WEIGHTS = RUNS_ROOT / "fantasyid_yolov8n_v2" / "weights" / "best.pt"
RUNTIME_YAML = YOLO_ROOT / "dataset_runtime.yaml"
BASE_YAML = YOLO_ROOT / "dataset.yaml"

RUN_NAME = "fantasyid_yolov8n_v2_upgrade"


def prepare_yaml() -> Path:
    src = RUNTIME_YAML if RUNTIME_YAML.exists() else BASE_YAML
    with src.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = dict(cfg)
    cfg["path"] = str(YOLO_ROOT)
    cfg["train"] = "images/train"
    val_dir = YOLO_ROOT / "images" / "val"
    cfg["val"] = "images/val" if (val_dir.exists() and any(val_dir.rglob("*.jpg"))) else "images/test"
    cfg["test"] = "images/test"
    out = YOLO_ROOT / "dataset_runtime.yaml"
    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return out


def main() -> None:
    if not BASE_WEIGHTS.exists():
        raise FileNotFoundError(f"Missing base weights: {BASE_WEIGHTS}")
    data_yaml = prepare_yaml()
    device = 0 if torch.cuda.is_available() else "cpu"

    print(f"Starting upgraded v2 training from: {BASE_WEIGHTS}")
    print(f"Data: {data_yaml}")
    print("Config: epochs=100 imgsz=768 batch=4")

    model = YOLO(str(BASE_WEIGHTS))
    model.train(
        data=str(data_yaml),
        epochs=100,
        imgsz=768,
        batch=4,
        workers=2,
        patience=25,
        lr0=0.003,
        project=str(RUNS_ROOT),
        name=RUN_NAME,
        exist_ok=True,
        device=device,
        save=True,
    )
    print(f"DONE. Best weights: {RUNS_ROOT / RUN_NAME / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
