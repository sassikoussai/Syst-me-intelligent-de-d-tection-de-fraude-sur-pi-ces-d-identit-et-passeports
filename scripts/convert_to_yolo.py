"""
STEP 3 - Convert FantasyID dataset to YOLO format.

IMPORTANT CONCEPTS (read this first):
1) What is YOLO format exactly?
   YOLO stores object annotations in a plain text file (.txt) per image.
   Each line in that .txt file represents one object:
       [class_id] [x_center] [y_center] [width] [height]
   where x_center, y_center, width, and height are normalized (0 to 1).

2) Why convert from JSON to .txt?
   The original dataset annotations are in JSON format with pixel coordinates.
   YOLO training expects labels in the YOLO .txt format. So we convert JSON
   boxes into YOLO lines so the model can read them during training.

3) What do normalized coordinates mean?
   Instead of absolute pixels (for example x=540), YOLO uses values relative
   to image size (for example x_center=0.42). This makes labels independent
   of resolution and consistent across images of different sizes.
   All normalized values must be between 0 and 1.

4) Formula example:
   x_center = (x + width/2) / image_width
   y_center = (y + height/2) / image_height
   norm_width = width / image_width
   norm_height = height / image_height

Classes used in this project:
    0 = face_manipulation
    1 = text_manipulation

Rule for bonafide (real) images:
    Create an empty .txt file (no objects).
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import List

import cv2
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "data" / "FantasyID_mini"
YOLO_ROOT = PROJECT_ROOT / "yolo_dataset"
IMAGES_ROOT = YOLO_ROOT / "images"
LABELS_ROOT = YOLO_ROOT / "labels"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def safe_print(message: str) -> None:
    """Print safely on terminals that may not support Unicode."""
    try:
        print(message)
    except UnicodeEncodeError:
        print(message.encode("ascii", errors="replace").decode("ascii"))


def list_images(folder: Path) -> List[Path]:
    """Recursively list image files under a folder."""
    if not folder.exists():
        return []
    paths: List[Path] = []
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            paths.append(p)
    return paths


def normalize_bbox(
    x: float,
    y: float,
    width: float,
    height: float,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float] | None:
    """
    Convert pixel bbox to YOLO normalized format.
    Returns None for invalid boxes.
    """
    if image_width <= 0 or image_height <= 0:
        return None
    if width <= 0 or height <= 0:
        return None

    # Clamp top-left inside image bounds.
    x = max(0.0, min(float(x), float(image_width - 1)))
    y = max(0.0, min(float(y), float(image_height - 1)))

    # Clamp width/height so box stays inside the image.
    width = min(float(width), float(image_width) - x)
    height = min(float(height), float(image_height) - y)
    if width <= 0 or height <= 0:
        return None

    x_center = (x + width / 2.0) / float(image_width)
    y_center = (y + height / 2.0) / float(image_height)
    norm_width = width / float(image_width)
    norm_height = height / float(image_height)

    # Final clamp to [0, 1].
    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    norm_width = max(0.0, min(1.0, norm_width))
    norm_height = max(0.0, min(1.0, norm_height))

    return x_center, y_center, norm_width, norm_height


def json_to_yolo(json_path: Path, image_path: Path) -> List[str]:
    """
    Convert one JSON annotation to YOLO label lines.

    Steps:
      - Open JSON
      - Read image dimensions via OpenCV
      - Extract altered face boxes -> class 0
      - Extract altered text boxes -> class 1
      - Normalize coordinates
      - Return YOLO text lines
    """
    yolo_lines: List[str] = []

    if not json_path.exists():
        safe_print(f"[WARN] Missing JSON for attack image: {json_path}")
        return yolo_lines

    image = cv2.imread(str(image_path))
    if image is None:
        safe_print(f"[WARN] OpenCV could not read image: {image_path}")
        return yolo_lines
    image_height, image_width = image.shape[:2]

    try:
        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        safe_print(f"[WARN] Failed to parse JSON {json_path}: {exc}")
        return yolo_lines

    regions = data.get("regions", [])
    if not isinstance(regions, list):
        safe_print(f"[WARN] JSON has invalid 'regions' format: {json_path}")
        return yolo_lines

    for region in regions:
        shape = region.get("shape_attributes", {})
        attrs = region.get("region_attributes", {})
        if shape.get("name") != "rect":
            continue
        if attrs.get("region_provenance") != "altered":
            continue

        field_name = str(attrs.get("field_name", "")).lower()
        class_id = 0 if field_name == "face" else 1

        try:
            x = float(shape.get("x", 0))
            y = float(shape.get("y", 0))
            width = float(shape.get("width", 0))
            height = float(shape.get("height", 0))
        except (TypeError, ValueError):
            safe_print(f"[WARN] Invalid bbox values in JSON: {json_path}")
            continue

        normalized = normalize_bbox(
            x=x,
            y=y,
            width=width,
            height=height,
            image_width=image_width,
            image_height=image_height,
        )
        if normalized is None:
            safe_print(f"[WARN] Skipped invalid bbox in {json_path}")
            continue

        x_center, y_center, norm_width, norm_height = normalized
        line = f"{class_id} {x_center:.6f} {y_center:.6f} {norm_width:.6f} {norm_height:.6f}"
        yolo_lines.append(line)

    return yolo_lines


def build_output_stem(split: str, image_path: Path) -> str:
    """
    Build a unique file stem so files from different folders don't overwrite.

    Example output stem:
      train__attack__digital_1__iphone15pro__usa-NF-1094
    """
    rel = image_path.relative_to(DATASET_ROOT / split)
    without_suffix = rel.with_suffix("")
    safe_name = "__".join(without_suffix.parts)
    return f"{split}__{safe_name}"


def copy_and_convert(split: str) -> tuple[int, int]:
    """
    Convert one split (train/val/test):
      - Copy all bonafide images and create empty labels
      - Copy all attack images and create YOLO labels from JSON
    Returns:
      (number_of_images_copied, number_of_labels_created)
    """
    split_root = DATASET_ROOT / split
    bonafide_root = split_root / "bonafide"
    attack_root = split_root / "attack"
    out_images = IMAGES_ROOT / split
    out_labels = LABELS_ROOT / split
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    bonafide_images = list_images(bonafide_root)
    attack_images = list_images(attack_root)
    all_images = bonafide_images + attack_images

    if not split_root.exists():
        safe_print(f"[WARN] Split folder not found, skipping: {split_root}")
        return 0, 0

    if not all_images:
        safe_print(f"[INFO] No images found for split: {split}")
        return 0, 0

    copied_images = 0
    created_labels = 0

    for image_path in tqdm(bonafide_images, desc=f"{split} bonafide", unit="img"):
        stem = build_output_stem(split, image_path)
        target_image = out_images / f"{stem}{image_path.suffix.lower()}"
        target_label = out_labels / f"{stem}.txt"
        try:
            shutil.copy2(image_path, target_image)
            target_label.write_text("", encoding="utf-8")
            copied_images += 1
            created_labels += 1
        except Exception as exc:
            safe_print(f"[WARN] Failed bonafide copy/label for {image_path}: {exc}")

    for image_path in tqdm(attack_images, desc=f"{split} attack", unit="img"):
        stem = build_output_stem(split, image_path)
        target_image = out_images / f"{stem}{image_path.suffix.lower()}"
        target_label = out_labels / f"{stem}.txt"
        json_path = image_path.with_suffix(".json")
        try:
            shutil.copy2(image_path, target_image)
            lines = json_to_yolo(json_path=json_path, image_path=image_path)
            label_text = "\n".join(lines)
            if label_text:
                label_text += "\n"
            target_label.write_text(label_text, encoding="utf-8")
            copied_images += 1
            created_labels += 1
        except Exception as exc:
            safe_print(f"[WARN] Failed attack copy/convert for {image_path}: {exc}")

    return copied_images, created_labels


def count_files(folder: Path, extensions: set[str]) -> int:
    """Count files recursively whose suffix is in extensions set."""
    if not folder.exists():
        return 0
    return sum(1 for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in extensions)


def main() -> None:
    safe_print("=" * 80)
    safe_print("Converting FantasyID dataset to YOLO format")
    safe_print("=" * 80)
    safe_print(f"Input dataset: {DATASET_ROOT}")
    safe_print(f"Output folder: {YOLO_ROOT}")

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_ROOT}")

    # Start clean to avoid mixing old and new conversions.
    if YOLO_ROOT.exists():
        shutil.rmtree(YOLO_ROOT)

    total_images = 0
    total_labels = 0
    split_stats = {}

    for split in ("train", "val", "test"):
        safe_print(f"\n[INFO] Processing split: {split}")
        img_count, label_count = copy_and_convert(split)
        split_stats[split] = {"images": img_count, "labels": label_count}
        total_images += img_count
        total_labels += label_count

    # Verification
    safe_print("\n" + "=" * 80)
    safe_print("Verification")
    safe_print("=" * 80)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    converted_images = count_files(IMAGES_ROOT, image_extensions)
    converted_labels = count_files(LABELS_ROOT, {".txt"})

    safe_print(f"Converted images: {converted_images}")
    safe_print(f"Converted labels: {converted_labels}")
    safe_print("Per-split stats:")
    for split, stats in split_stats.items():
        safe_print(f"  - {split}: images={stats['images']} labels={stats['labels']}")

    sample_label_files = list(LABELS_ROOT.rglob("*.txt")) if LABELS_ROOT.exists() else []
    if sample_label_files:
        random_label = random.choice(sample_label_files)
        safe_print(f"\nRandom sample label file: {random_label}")
        try:
            content = random_label.read_text(encoding="utf-8").strip()
            safe_print("Content:")
            safe_print(content if content else "(empty file - bonafide image)")
        except Exception as exc:
            safe_print(f"[WARN] Could not read sample label file: {exc}")
    else:
        safe_print("[WARN] No label files found for sample preview.")

    if converted_images == converted_labels:
        safe_print("\n✅ Conversion complete!")
    else:
        safe_print("\n[WARN] Conversion finished, but image/label counts do not match.")

    safe_print(f"Final stats -> images: {converted_images}, labels: {converted_labels}")


if __name__ == "__main__":
    main()
