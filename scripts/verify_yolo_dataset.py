"""
STEP 4 - Verify YOLO dataset annotations visually.

Why verify before training?
- Verification catches annotation mistakes early (wrong class, wrong box position,
  wrong normalization, missing files, etc.).
- Fixing these problems before training saves time and avoids bad experiments.

What happens if labels are wrong?
- The model learns from the labels you provide.
- If labels are incorrect, the model learns incorrect patterns and prediction
  quality drops (or fails completely).

How to read the .yaml file:
- path: dataset root folder.
- train / val / test: relative folders for split images.
- nc: number of classes.
- names: class names by index (0 -> first name, 1 -> second name, ...).
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import List

import cv2
import matplotlib.pyplot as plt
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_YAML = PROJECT_ROOT / "yolo_dataset" / "dataset.yaml"
YOLO_ROOT = PROJECT_ROOT / "yolo_dataset"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Colors are BGR for OpenCV drawing:
# RED for class 0 (face_manipulation), BLUE for class 1 (text_manipulation).
CLASS_COLORS = {
    0: (0, 0, 255),   # Red
    1: (255, 0, 0),   # Blue
}
CLASS_NAMES = {
    0: "face_manipulation",
    1: "text_manipulation",
}


def safe_print(message: str) -> None:
    """Print safely on terminals with limited unicode support."""
    try:
        print(message)
    except UnicodeEncodeError:
        print(message.encode("ascii", errors="replace").decode("ascii"))


def load_yaml_config(yaml_path: Path) -> dict:
    """Load dataset.yaml and print its content."""
    if not yaml_path.exists():
        raise FileNotFoundError(f"dataset.yaml not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    safe_print("=" * 80)
    safe_print("dataset.yaml content")
    safe_print("=" * 80)
    safe_print(yaml.dump(config, sort_keys=False, allow_unicode=True))
    return config


def get_train_images(config: dict) -> List[Path]:
    """Collect train images based on YAML settings."""
    # User requested "path: /yolo_dataset" in YAML.
    # In this local project we resolve it to PROJECT_ROOT / 'yolo_dataset'.
    train_rel = Path(config["train"])
    train_dir = YOLO_ROOT / train_rel
    if not train_dir.exists():
        return []

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return [p for p in train_dir.rglob("*") if p.is_file() and p.suffix.lower() in image_exts]


def yolo_to_xyxy(
    x_center: float,
    y_center: float,
    width: float,
    height: float,
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int]:
    """Convert YOLO normalized box to pixel coordinates (x1, y1, x2, y2)."""
    x_center_px = x_center * img_w
    y_center_px = y_center * img_h
    w_px = width * img_w
    h_px = height * img_h

    x1 = int(max(0, x_center_px - w_px / 2))
    y1 = int(max(0, y_center_px - h_px / 2))
    x2 = int(min(img_w - 1, x_center_px + w_px / 2))
    y2 = int(min(img_h - 1, y_center_px + h_px / 2))
    return x1, y1, x2, y2


def draw_labels_on_image(image_path: Path, labels_root: Path) -> tuple:
    """Read one image + label txt and return annotated RGB image for plotting."""
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"Could not load image: {image_path}")

    img_h, img_w = image_bgr.shape[:2]
    label_path = labels_root / f"{image_path.stem}.txt"

    if label_path.exists():
        lines = label_path.read_text(encoding="utf-8").strip().splitlines()
    else:
        lines = []
        safe_print(f"[WARN] Missing label file: {label_path}")

    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            safe_print(f"[WARN] Invalid label line in {label_path}: '{line}'")
            continue
        try:
            class_id = int(parts[0])
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])
        except ValueError:
            safe_print(f"[WARN] Failed to parse label line in {label_path}: '{line}'")
            continue

        x1, y1, x2, y2 = yolo_to_xyxy(x_center, y_center, width, height, img_w, img_h)
        color = CLASS_COLORS.get(class_id, (0, 255, 255))  # fallback: yellow
        name = CLASS_NAMES.get(class_id, f"class_{class_id}")

        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            image_bgr,
            name,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return image_rgb, label_path


def main() -> None:
    config = load_yaml_config(DATASET_YAML)

    train_images = get_train_images(config)
    if not train_images:
        raise RuntimeError("No train images found in yolo_dataset/images/train.")

    sample_count = min(5, len(train_images))
    sampled_images = random.sample(train_images, sample_count)

    labels_train_dir = YOLO_ROOT / "labels" / "train"
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = NOTEBOOKS_DIR / "yolo_verification.png"

    cols = 3
    rows = (sample_count + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 5 * rows))

    # Make axes always iterable in a simple flat list.
    if hasattr(axes, "flatten"):
        axes_list = axes.flatten()
    else:
        axes_list = [axes]

    for idx, image_path in enumerate(sampled_images):
        ax = axes_list[idx]
        image_rgb, label_path = draw_labels_on_image(image_path, labels_train_dir)
        ax.imshow(image_rgb)
        ax.set_title(f"{image_path.name}\n{label_path.name}", fontsize=10)
        ax.axis("off")

    # Turn off unused subplots (if grid has extra cells).
    for idx in range(sample_count, len(axes_list)):
        axes_list[idx].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    safe_print(f"[OK] Saved verification image: {output_path}")


if __name__ == "__main__":
    main()
