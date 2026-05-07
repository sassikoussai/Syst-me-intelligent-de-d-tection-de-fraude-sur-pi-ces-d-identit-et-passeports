"""
STEP 6 - Evaluate the trained YOLO model.

PART A - Metrics explained (beginner-friendly):

- mAP50:
  mean Average Precision at IoU threshold = 0.50.
  Intuition: "How often does the model find the right zone with at least 50% overlap?"

- mAP50-95:
  stricter metric, averaged across IoU thresholds from 0.50 to 0.95.
  This metric is harder because it rewards more precise localization.

- Precision:
  Of all detections made by the model, how many are correct?
  High precision means fewer false alarms.

- Recall:
  Of all real manipulations present in images, how many did the model find?
  High recall means fewer misses.

- IoU (Intersection over Union):
  How well a predicted box matches the ground-truth box.
  IoU = area of overlap / area of union

- F1 Score:
  Balance between precision and recall.
  Formula: F1 = 2 * (Precision * Recall) / (Precision + Recall)
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO
import yaml
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
YOLO_ROOT = PROJECT_ROOT / "yolo_dataset"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# PART B - Requested model path (with local fallback for this project).
REQUESTED_MODEL_PATH = Path("/runs/fantasyid_yolov8n/weights/best.pt")
LOCAL_MODEL_PATH = PROJECT_ROOT / "runs" / "fantasyid_yolov8n" / "weights" / "best.pt"

# PART D requested save path for confusion matrix.
CONFUSION_SAVE_PATH = Path("D:/fantasyid_project/notebooks/confusion_matrix.png")


def safe_print(text: str) -> None:
    """Print text safely on terminals with limited unicode support."""
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode("ascii", errors="replace").decode("ascii"))


def resolve_model_path() -> Path:
    """Use requested model path if it exists, otherwise use local project path."""
    if REQUESTED_MODEL_PATH.exists():
        return REQUESTED_MODEL_PATH
    return LOCAL_MODEL_PATH


def resolve_eval_yaml() -> Path:
    """
    Use runtime YAML if available (contains correct Windows paths + val fallback),
    otherwise use the original dataset.yaml.
    """
    runtime_yaml = YOLO_ROOT / "dataset_runtime.yaml"
    if runtime_yaml.exists():
        return runtime_yaml
    return YOLO_ROOT / "dataset.yaml"


def select_device() -> object:
    """Use GPU 0 if available, otherwise CPU."""
    return 0 if torch.cuda.is_available() else "cpu"


def compute_f1(precision: float, recall: float) -> float:
    """Compute F1 safely."""
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def extract_metrics(results, class_names: Dict[int, str]) -> None:
    """
    PART C:
    Print metrics overall and per class.
    """
    box = results.box
    overall_p = float(getattr(box, "mp", 0.0))
    overall_r = float(getattr(box, "mr", 0.0))
    overall_map50 = float(getattr(box, "map50", 0.0))
    overall_map5095 = float(getattr(box, "map", 0.0))
    overall_f1 = compute_f1(overall_p, overall_r)

    safe_print("\n=== Overall metrics ===")
    safe_print(f"Precision: {overall_p:.4f}")
    safe_print(f"Recall: {overall_r:.4f}")
    safe_print(f"mAP50: {overall_map50:.4f}")
    safe_print(f"mAP50-95: {overall_map5095:.4f}")
    safe_print(f"F1 Score: {overall_f1:.4f}")

    # Per-class vectors can vary by ultralytics version.
    map50_per_class = list(getattr(box, "maps", []))
    p_per_class = list(getattr(box, "p", []))
    r_per_class = list(getattr(box, "r", []))

    safe_print("\n=== Per-class metrics ===")
    for class_id, class_name in class_names.items():
        p_val = float(p_per_class[class_id]) if class_id < len(p_per_class) else 0.0
        r_val = float(r_per_class[class_id]) if class_id < len(r_per_class) else 0.0
        # 'maps' is usually mAP50-95 per class.
        map95_val = float(map50_per_class[class_id]) if class_id < len(map50_per_class) else 0.0
        f1_val = compute_f1(p_val, r_val)
        safe_print(f"- {class_name}: Precision={p_val:.4f}, Recall={r_val:.4f}, mAP50-95={map95_val:.4f}, F1={f1_val:.4f}")


def build_image_level_confusion(
    model: YOLO,
    test_images: List[Path],
    labels_dir: Path,
    device: object,
    conf_threshold: float = 0.25,
) -> np.ndarray:
    """
    PART D:
    Build a 2x2 confusion matrix at image level:
      GT real/fake vs Pred real/fake

    Definitions:
      - GT fake: label file has at least one line
      - GT real: label file is empty
      - Pred fake: model outputs at least one box above threshold
      - Pred real: model outputs no boxes above threshold

    Matrix layout:
      [[TP, FN],
       [FP, TN]]
    where positive = fake.
    """
    tp = fp = fn = tn = 0

    predictions = model.predict(
        source=[str(p) for p in test_images],
        conf=conf_threshold,
        device=device,
        verbose=False,
    )

    for image_path, pred in zip(test_images, predictions):
        label_path = labels_dir / f"{image_path.stem}.txt"
        gt_lines = label_path.read_text(encoding="utf-8").strip().splitlines() if label_path.exists() else []
        gt_fake = len(gt_lines) > 0
        pred_fake = len(pred.boxes) > 0

        if gt_fake and pred_fake:
            tp += 1
        elif gt_fake and not pred_fake:
            fn += 1
        elif not gt_fake and pred_fake:
            fp += 1
        else:
            tn += 1

    return np.array([[tp, fn], [fp, tn]], dtype=int)


def save_confusion_matrix_plot(cm: np.ndarray, output_path: Path) -> None:
    """Plot and save the 2x2 confusion matrix."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = np.array([["TP", "FN"], ["FP", "TN"]])

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.title("Image-level Confusion Matrix (Fake vs Real)")
    plt.xlabel("Predicted")
    plt.ylabel("Ground Truth")
    plt.xticks([0, 1], ["Pred Fake", "Pred Real"])
    plt.yticks([0, 1], ["GT Fake", "GT Real"])

    for i in range(2):
        for j in range(2):
            plt.text(j, i, f"{labels[i, j]}\n{cm[i, j]}", ha="center", va="center", color="black")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    safe_print(f"[OK] Saved confusion matrix: {output_path}")


def sample_for_visuals(test_images_dir: Path, labels_dir: Path) -> List[Path]:
    """
    PART E:
    Sample 10 images:
      - 5 bonafide (empty labels)
      - 5 attack (non-empty labels)
    """
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [p for p in test_images_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts]

    bonafide = []
    attack = []
    for img in images:
        label_path = labels_dir / f"{img.stem}.txt"
        lines = label_path.read_text(encoding="utf-8").strip().splitlines() if label_path.exists() else []
        if len(lines) == 0:
            bonafide.append(img)
        else:
            attack.append(img)

    n_bona = min(5, len(bonafide))
    n_attack = min(5, len(attack))
    chosen = random.sample(bonafide, n_bona) + random.sample(attack, n_attack)
    random.shuffle(chosen)
    return chosen


def draw_predictions_with_status(
    model: YOLO,
    image_paths: List[Path],
    labels_dir: Path,
    output_path: Path,
    device: object,
    conf_threshold: float = 0.25,
) -> None:
    """
    Draw detections and image-level correctness:
      - GREEN border: correct
      - RED border: wrong
    """
    if not image_paths:
        safe_print("[WARN] No images available for visual result grid.")
        return

    preds = model.predict(
        source=[str(p) for p in image_paths],
        conf=conf_threshold,
        device=device,
        verbose=False,
    )

    cols = 5
    rows = (len(image_paths) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.array(axes).reshape(-1)

    for idx, (img_path, pred) in enumerate(zip(image_paths, preds)):
        ax = axes[idx]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            ax.axis("off")
            ax.set_title(f"Failed: {img_path.name}")
            continue

        label_path = labels_dir / f"{img_path.stem}.txt"
        gt_lines = label_path.read_text(encoding="utf-8").strip().splitlines() if label_path.exists() else []
        gt_fake = len(gt_lines) > 0
        pred_fake = len(pred.boxes) > 0
        correct = (gt_fake == pred_fake)

        # Draw predicted boxes and confidence.
        for box in pred.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0].cpu().numpy())
            cls_id = int(box.cls[0].cpu().numpy())
            class_name = model.names.get(cls_id, f"class_{cls_id}")
            cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(
                bgr,
                f"{class_name} {conf:.2f}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        # Add border for correctness: green if correct, red if wrong.
        border_color = (0, 255, 0) if correct else (0, 0, 255)
        h, w = bgr.shape[:2]
        cv2.rectangle(bgr, (0, 0), (w - 1, h - 1), border_color, 12)

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)
        ax.set_title(f"{img_path.name}\nGT:{'FAKE' if gt_fake else 'REAL'} Pred:{'FAKE' if pred_fake else 'REAL'}")
        ax.axis("off")

    for idx in range(len(image_paths), len(axes)):
        axes[idx].axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    safe_print(f"[OK] Saved test visual results: {output_path}")


def evaluate_attack_type(
    model: YOLO,
    test_images_dir: Path,
    attack_type: str,
    device: object,
    conf_threshold: float = 0.25,
) -> Tuple[str, int, float]:
    """
    PART F:
    Evaluate one attack type by image-level detection rate.
    Returns (attack_type, sample_count, detection_rate).
    """
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [
        p for p in test_images_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in exts and f"__attack__{attack_type}__" in p.stem
    ]

    if not images:
        safe_print(f"[WARN] No test images found for attack type: {attack_type}")
        return attack_type, 0, 0.0

    preds = model.predict(
        source=[str(p) for p in images],
        conf=conf_threshold,
        device=device,
        verbose=False,
    )
    hits = sum(1 for pred in preds if len(pred.boxes) > 0)
    rate = hits / len(images)
    safe_print(f"- {attack_type}: detected {hits}/{len(images)} images (rate={rate:.3f})")
    return attack_type, len(images), rate


def main() -> None:
    random.seed(42)

    model_path = resolve_model_path()
    eval_yaml = resolve_eval_yaml()
    test_images_dir = YOLO_ROOT / "images" / "test"
    test_labels_dir = YOLO_ROOT / "labels" / "test"

    if not model_path.exists():
        raise FileNotFoundError(f"Model weights not found: {model_path}")
    if not eval_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {eval_yaml}")
    if not test_images_dir.exists():
        raise FileNotFoundError(f"Test images folder not found: {test_images_dir}")

    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

    safe_print(f"Using model: {model_path}")
    safe_print(f"Using data config: {eval_yaml}")

    model = YOLO(str(model_path))
    device = select_device()

    # PART C - Run evaluation on test split.
    safe_print("\nRunning model.val() on test split...")
    results = model.val(
        data=str(eval_yaml),
        split="test",
        imgsz=640,
        batch=8,
        device=device,
        plots=True,
    )

    class_names = {
        0: "face_manipulation",
        1: "text_manipulation",
    }
    extract_metrics(results, class_names)

    # PART D - Confusion matrix (image-level fake vs real).
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    test_images = [p for p in test_images_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts]
    cm = build_image_level_confusion(model, test_images, test_labels_dir, device=device, conf_threshold=0.25)
    save_confusion_matrix_plot(cm, CONFUSION_SAVE_PATH)

    # Also store a copy in the project notebooks folder.
    save_confusion_matrix_plot(cm, NOTEBOOKS_DIR / "confusion_matrix.png")

    # PART E - Visual results on random 10 test images.
    samples = sample_for_visuals(test_images_dir, test_labels_dir)
    draw_predictions_with_status(
        model=model,
        image_paths=samples,
        labels_dir=test_labels_dir,
        output_path=NOTEBOOKS_DIR / "test_results.png",
        device=device,
        conf_threshold=0.25,
    )

    # PART F - Per attack-type analysis.
    safe_print("\nPer-attack-type evaluation:")
    attack_types = ["digital_3", "facedancer", "textdiffuserft"]
    stats = [evaluate_attack_type(model, test_images_dir, at, device=device) for at in attack_types]
    valid_stats = [s for s in stats if s[1] > 0]

    if valid_stats:
        hardest = min(valid_stats, key=lambda x: x[2])
        hardest_text = (
            f"Hardest attack type to detect: {hardest[0]}\n"
            f"Detection rate: {hardest[2]:.4f}\n"
            f"Sample count: {hardest[1]}\n"
        )
    else:
        hardest_text = (
            "Hardest attack type could not be determined.\n"
            "No images found for digital_3, facedancer, or textdiffuserft in the test split.\n"
        )

    hardest_file = NOTEBOOKS_DIR / "hardest_attack_type.txt"
    hardest_file.write_text(hardest_text, encoding="utf-8")
    safe_print(f"\n{hardest_text.strip()}")
    safe_print(f"[OK] Saved hardest attack summary: {hardest_file}")


if __name__ == "__main__":
    main()
