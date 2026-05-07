"""
Tune confidence threshold for best image-level F1 on validation split,
then print per-class metrics from YOLO validation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
YOLO_ROOT = PROJECT_ROOT / "yolo_dataset"
RUNS_ROOT = PROJECT_ROOT / "runs"
WEIGHTS = RUNS_ROOT / "fantasyid_yolov8n_v2_upgrade" / "weights" / "best.pt"
DATA_YAML = YOLO_ROOT / "dataset_runtime.yaml"


def f1_score(p: float, r: float) -> float:
    return 0.0 if (p + r) == 0 else (2 * p * r / (p + r))


def get_val_dirs() -> tuple[Path, Path]:
    with DATA_YAML.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    val_rel = cfg.get("val", "images/test")
    val_img_dir = YOLO_ROOT / val_rel
    split = Path(val_rel).parts[-1]
    val_lbl_dir = YOLO_ROOT / "labels" / split
    return val_img_dir, val_lbl_dir


def load_gt_and_preds(model: YOLO, val_img_dir: Path, val_lbl_dir: Path) -> List[Dict]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    imgs = sorted([p for p in val_img_dir.rglob("*") if p.suffix.lower() in exts and p.is_file()])
    preds = model.predict(source=[str(p) for p in imgs], conf=0.001, iou=0.5, verbose=False)

    rows = []
    for img_path, pred in zip(imgs, preds):
        lbl = val_lbl_dir / f"{img_path.stem}.txt"
        gt_lines = lbl.read_text(encoding="utf-8").strip().splitlines() if lbl.exists() else []
        gt_fake = len(gt_lines) > 0
        rows.append({"pred": pred, "gt_fake": gt_fake})
    return rows


def tune_threshold(rows: List[Dict]) -> tuple[float, float, float, float]:
    best_thr, best_f1, best_p, best_r = 0.5, -1.0, 0.0, 0.0
    for t in [round(x, 2) for x in [0.1 + i * 0.05 for i in range(17)]]:
        tp = fp = fn = 0
        for row in rows:
            pred = row["pred"]
            gt_fake = row["gt_fake"]
            pred_fake = False
            if len(pred.boxes) > 0:
                confs = pred.boxes.conf.cpu().numpy().tolist()
                pred_fake = any(c >= t for c in confs)
            if pred_fake and gt_fake:
                tp += 1
            elif pred_fake and not gt_fake:
                fp += 1
            elif (not pred_fake) and gt_fake:
                fn += 1
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = f1_score(p, r)
        if f1 > best_f1:
            best_f1, best_thr, best_p, best_r = f1, t, p, r
    return best_thr, best_f1, best_p, best_r


def main() -> None:
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"Weights not found: {WEIGHTS}")
    model = YOLO(str(WEIGHTS))
    val_img_dir, val_lbl_dir = get_val_dirs()

    rows = load_gt_and_preds(model, val_img_dir, val_lbl_dir)
    best_thr, best_f1, best_p, best_r = tune_threshold(rows)
    print(f"Best threshold (val image-level F1): {best_thr:.2f}")
    print(f"Precision={best_p:.4f} Recall={best_r:.4f} F1={best_f1:.4f}")

    print("\nPer-class re-evaluation (YOLO metrics on test split):")
    res = model.val(data=str(DATA_YAML), split="test", imgsz=768, batch=4, device=0, plots=False)
    box = res.box
    print(f"Overall: P={box.mp:.4f} R={box.mr:.4f} mAP50={box.map50:.4f} mAP50-95={box.map:.4f}")
    p = list(getattr(box, "p", []))
    r = list(getattr(box, "r", []))
    maps = list(getattr(box, "maps", []))
    names = {0: "face_manipulation", 1: "text_manipulation"}
    for i in [0, 1]:
        pi = p[i] if i < len(p) else 0.0
        ri = r[i] if i < len(r) else 0.0
        mi = maps[i] if i < len(maps) else 0.0
        print(f"{names[i]}: P={pi:.4f} R={ri:.4f} mAP50-95={mi:.4f} F1={f1_score(pi,ri):.4f}")


if __name__ == "__main__":
    main()
