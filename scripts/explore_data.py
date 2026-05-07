"""
Step 2 - Data Exploration for FantasyID.

This script is intentionally beginner-friendly and heavily commented.
It covers:
  PART A: CSV exploration + class chart
  PART B: Folder structure exploration
  PART C: JSON reading and bounding-box extraction
  PART D: Side-by-side sample visualization with red bounding boxes

How to run:
    python scripts/explore_data.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd


# Project root = one folder above this script's folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# User asked for "/data/FantasyID_mini/".
# In this project, that maps to "<project_root>/data/FantasyID_mini".
DATASET_ROOT = PROJECT_ROOT / "data" / "FantasyID_mini"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# We keep JPG-focused counting (as requested), but image loading supports these.
JPG_GLOB = "*.jpg"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def title_block(text: str) -> None:
    """Print a readable section title."""
    print("\n" + "=" * 80)
    print(text)
    print("=" * 80)


def list_images_recursive(folder: Path) -> List[Path]:
    """Find image files recursively under a folder."""
    files: List[Path] = []
    if not folder.exists():
        return files
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            files.append(path)
    return files


def parse_path_metadata(path: Path) -> Dict[str, str]:
    """
    Parse metadata from a dataset path.

    Expected patterns:
      bonafide: split/bonafide/device/file.ext
      attack:   split/attack/digital_X/device/file.ext
    """
    rel_parts = path.relative_to(DATASET_ROOT).parts
    split = rel_parts[0] if len(rel_parts) > 0 else "unknown"
    label = rel_parts[1] if len(rel_parts) > 1 else "unknown"

    attack_type = "none"
    device = "unknown"

    if label == "bonafide":
        device = rel_parts[2] if len(rel_parts) > 2 else "unknown"
    elif label == "attack":
        attack_type = rel_parts[2] if len(rel_parts) > 2 else "unknown"
        device = rel_parts[3] if len(rel_parts) > 3 else "unknown"

    return {
        "split": split,
        "label": label,
        "attack_type": attack_type,
        "device": device,
        "image_id": path.stem,
        "image_path": str(path),
        "json_path": str(path.with_suffix(".json")),
    }


def load_csv_or_build_from_folders(csv_path: Path, split_name: str) -> pd.DataFrame:
    """
    Load split CSV if it exists.
    If missing, build an equivalent DataFrame from folder structure.
    """
    if csv_path.exists():
        print(f"[INFO] Loading CSV: {csv_path}")
        return pd.read_csv(csv_path)

    print(f"[WARN] CSV missing: {csv_path}")
    print(f"[INFO] Building fallback DataFrame for '{split_name}' from folders...")

    split_folder = DATASET_ROOT / split_name
    image_paths = list_images_recursive(split_folder)
    records = [parse_path_metadata(p) for p in image_paths]
    return pd.DataFrame(records)


def print_head_and_columns(name: str, df: pd.DataFrame) -> None:
    """Print first 5 rows and explain columns."""
    title_block(f"{name.upper()} - First 5 Rows")
    if df.empty:
        print("DataFrame is empty.")
    else:
        print(df.head(5).to_string(index=False))

    title_block(f"{name.upper()} - Columns + Meanings")
    if df.empty:
        print("No columns available because this DataFrame is empty.")
        return

    meanings = {
        "split": "Dataset split (train, val, or test).",
        "label": "Class label: bonafide (real) or attack (fake).",
        "attack_type": "Attack subtype (digital_1 / digital_2), or none for bonafide.",
        "device": "Capture device (for example huawei, iphone15pro, scan).",
        "image_id": "Image/card identifier (usually the filename without extension).",
        "image_path": "Absolute or project-relative path to the image file.",
        "json_path": "Path to the annotation JSON file matching that image.",
    }

    for col in df.columns:
        description = meanings.get(col, "No predefined explanation for this column.")
        print(f"- {col}: {description}")


def class_counts_per_split(split_frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return class counts table with one row per split."""
    rows: List[Dict[str, int | str]] = []

    for split_name, df in split_frames.items():
        if "label" in df.columns:
            label_series = df["label"].astype(str).str.lower()
            bonafide = int((label_series == "bonafide").sum())
            attack = int((label_series == "attack").sum())
        else:
            bonafide, attack = 0, 0

        rows.append(
            {
                "split": split_name,
                "total": int(len(df)),
                "bonafide": bonafide,
                "attack": attack,
            }
        )
    return pd.DataFrame(rows)


def save_class_distribution_chart(summary_df: pd.DataFrame, output_path: Path) -> None:
    """Save a grouped bar chart for class distribution."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if summary_df.empty:
        print("[WARN] Summary table is empty. Skipping class chart.")
        return

    x = range(len(summary_df))
    width = 0.35

    plt.figure(figsize=(8, 5))
    plt.bar(
        [i - width / 2 for i in x],
        summary_df["bonafide"],
        width=width,
        label="bonafide",
    )
    plt.bar(
        [i + width / 2 for i in x],
        summary_df["attack"],
        width=width,
        label="attack",
    )
    plt.xticks(list(x), summary_df["split"])
    plt.ylabel("Number of Images")
    plt.title("Class Distribution per Split")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"[OK] Saved class distribution chart: {output_path}")


def count_jpg(folder: Path) -> int:
    """Count .jpg files recursively in a folder."""
    if not folder.exists():
        return 0
    return sum(1 for _ in folder.rglob(JPG_GLOB))


def get_device_count_table() -> pd.DataFrame:
    """Build the PART B summary table."""
    train_bonafide = DATASET_ROOT / "train" / "bonafide"
    train_d1 = DATASET_ROOT / "train" / "attack" / "digital_1"
    train_d2 = DATASET_ROOT / "train" / "attack" / "digital_2"

    device_names = ["huawei", "iphone15pro", "scan"]
    rows = []
    for device in device_names:
        rows.append(
            {
                "device": device,
                "train/bonafide (.jpg)": count_jpg(train_bonafide / device),
                "train/attack/digital_1 (.jpg)": count_jpg(train_d1 / device),
                "train/attack/digital_2 (.jpg)": count_jpg(train_d2 / device),
            }
        )
    return pd.DataFrame(rows)


def get_first_json_in_folder(folder: Path) -> Optional[Path]:
    """Return one JSON file from folder (alphabetical order), or None."""
    if not folder.exists():
        return None
    candidates = sorted(folder.glob("*.json"))
    return candidates[0] if candidates else None


def pretty_print_json(path: Path) -> dict:
    """Load JSON and print it in an easy-to-read format."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Some Windows terminals cannot print every Unicode character.
    # Fallback to ASCII-safe output if needed.
    try:
        print(json.dumps(data, indent=4, ensure_ascii=False))
    except UnicodeEncodeError:
        print(json.dumps(data, indent=4, ensure_ascii=True))
    return data


def extract_altered_bboxes(annotation: dict) -> Tuple[List[dict], List[dict]]:
    """
    Extract altered bounding boxes for:
      1) Face manipulations (field_name == 'face')
      2) Text manipulations (field_name != 'face')

    Each bbox dict has: field_name, x, y, width, height
    """
    face_bboxes: List[dict] = []
    text_bboxes: List[dict] = []

    regions = annotation.get("regions", [])
    for region in regions:
        shape = region.get("shape_attributes", {})
        attrs = region.get("region_attributes", {})
        if shape.get("name") != "rect":
            continue
        if attrs.get("region_provenance") != "altered":
            continue

        bbox = {
            "field_name": attrs.get("field_name", "unknown"),
            "x": int(shape.get("x", 0)),
            "y": int(shape.get("y", 0)),
            "width": int(shape.get("width", 0)),
            "height": int(shape.get("height", 0)),
        }

        if bbox["field_name"] == "face":
            face_bboxes.append(bbox)
        else:
            text_bboxes.append(bbox)

    return face_bboxes, text_bboxes


def find_common_triplet() -> Optional[Tuple[Path, Path, Path, Path, Path]]:
    """
    Find one card ID that exists in:
      - train/bonafide/<device>/<id>.jpg
      - train/attack/digital_1/<device>/<id>.jpg
      - train/attack/digital_2/<device>/<id>.jpg

    Returns:
      (real_img, d1_img, d2_img, d1_json, d2_json)
    """
    bonafide_paths = list_images_recursive(DATASET_ROOT / "train" / "bonafide")
    d1_paths = list_images_recursive(DATASET_ROOT / "train" / "attack" / "digital_1")
    d2_paths = list_images_recursive(DATASET_ROOT / "train" / "attack" / "digital_2")

    def key_for(path: Path) -> Tuple[str, str]:
        parts = path.relative_to(DATASET_ROOT).parts
        # bonafide: train/bonafide/device/file
        # attack:   train/attack/digital_x/device/file
        if "bonafide" in parts:
            device = parts[2]
        else:
            device = parts[3]
        return device, path.stem

    bonafide_map = {key_for(p): p for p in bonafide_paths}
    d1_map = {key_for(p): p for p in d1_paths}
    d2_map = {key_for(p): p for p in d2_paths}

    common_keys = sorted(set(bonafide_map).intersection(d1_map).intersection(d2_map))
    if not common_keys:
        return None

    chosen_key = common_keys[0]
    real_img = bonafide_map[chosen_key]
    d1_img = d1_map[chosen_key]
    d2_img = d2_map[chosen_key]
    return real_img, d1_img, d2_img, d1_img.with_suffix(".json"), d2_img.with_suffix(".json")


def draw_red_bboxes(ax, bboxes: Iterable[dict]) -> None:
    """Draw bounding boxes in red on a matplotlib axis."""
    for bbox in bboxes:
        rect = Rectangle(
            (bbox["x"], bbox["y"]),
            bbox["width"],
            bbox["height"],
            linewidth=2,
            edgecolor="red",
            facecolor="none",
        )
        ax.add_patch(rect)


def create_sample_comparison_figure(output_path: Path) -> None:
    """Create PART D image with real + two attack methods."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    triplet = find_common_triplet()
    if triplet is None:
        print("[WARN] Could not find a common REAL/digital_1/digital_2 image triplet.")
        print("[INFO] This can happen if image files are missing in the mini dataset.")
        return

    real_img_path, d1_img_path, d2_img_path, d1_json_path, d2_json_path = triplet
    print(f"[INFO] Using card: {real_img_path.stem}")

    real_img = plt.imread(real_img_path)
    d1_img = plt.imread(d1_img_path)
    d2_img = plt.imread(d2_img_path)

    d1_ann = {}
    d2_ann = {}
    if d1_json_path.exists():
        with d1_json_path.open("r", encoding="utf-8") as f:
            d1_ann = json.load(f)
    if d2_json_path.exists():
        with d2_json_path.open("r", encoding="utf-8") as f:
            d2_ann = json.load(f)

    d1_face, d1_text = extract_altered_bboxes(d1_ann)
    d2_face, d2_text = extract_altered_bboxes(d2_ann)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(real_img)
    axes[0].set_title("REAL")
    axes[0].axis("off")

    axes[1].imshow(d1_img)
    draw_red_bboxes(axes[1], d1_face + d1_text)
    axes[1].set_title("FAKE - Face+Text (method 1)")
    axes[1].axis("off")

    axes[2].imshow(d2_img)
    draw_red_bboxes(axes[2], d2_face + d2_text)
    axes[2].set_title("FAKE - Face+Text (method 2)")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"[OK] Saved sample comparison figure: {output_path}")


def main() -> None:
    title_block("FantasyID Data Exploration Script")
    print(f"Dataset root: {DATASET_ROOT}")

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_ROOT}")

    # ---------------------------------------------------------------------
    # PART A - Read and analyze CSV files
    # ---------------------------------------------------------------------
    title_block("PART A - CSV Exploration")
    split_frames: Dict[str, pd.DataFrame] = {}
    for split_name in ("train", "val", "test"):
        csv_path = DATASET_ROOT / f"{split_name}.csv"
        split_frames[split_name] = load_csv_or_build_from_folders(csv_path, split_name)
        print_head_and_columns(split_name, split_frames[split_name])

    summary_df = class_counts_per_split(split_frames)
    title_block("PART A - Split Counts")
    print(summary_df.to_string(index=False))

    class_plot_path = NOTEBOOKS_DIR / "class_distribution.png"
    save_class_distribution_chart(summary_df, class_plot_path)

    # ---------------------------------------------------------------------
    # PART B - Explore folder structure
    # ---------------------------------------------------------------------
    title_block("PART B - Folder Structure Exploration")
    b1 = count_jpg(DATASET_ROOT / "train" / "bonafide")
    b2 = count_jpg(DATASET_ROOT / "train" / "attack" / "digital_1")
    b3 = count_jpg(DATASET_ROOT / "train" / "attack" / "digital_2")
    print(f"Total .jpg in train/bonafide/: {b1}")
    print(f"Total .jpg in train/attack/digital_1/: {b2}")
    print(f"Total .jpg in train/attack/digital_2/: {b3}")

    device_table = get_device_count_table()
    print("\nDevice-level summary table (.jpg counts):")
    print(device_table.to_string(index=False))

    # ---------------------------------------------------------------------
    # PART C - Read and understand one JSON file
    # ---------------------------------------------------------------------
    title_block("PART C - JSON Exploration")
    json_folder = DATASET_ROOT / "train" / "attack" / "digital_1" / "iphone15pro"
    one_json = get_first_json_in_folder(json_folder)

    if one_json is None:
        print(f"[WARN] No JSON file found in: {json_folder}")
    else:
        print(f"Chosen JSON file: {one_json}")

        # Field explanation:
        # - person_info: basic identity metadata linked to the card/person.
        # - regions: list of annotated rectangles and their semantic meaning.
        #   - shape_attributes: geometry of the annotation (x, y, width, height).
        #   - region_attributes: metadata for that region:
        #       * field_name: what area this box refers to (face, name, dob, etc.)
        #       * region_provenance: "original" or "altered"
        #       * org_value/new_value: original vs manipulated text values (when present)
        # - cropping_info: how the original large image was transformed/cropped.
        annotation = pretty_print_json(one_json)

        face_bboxes, text_bboxes = extract_altered_bboxes(annotation)
        print("\nAltered FACE bounding boxes:")
        print(json.dumps(face_bboxes, indent=4))
        print("\nAltered TEXT bounding boxes:")
        print(json.dumps(text_bboxes, indent=4))

    # ---------------------------------------------------------------------
    # PART D - Visualize sample images
    # ---------------------------------------------------------------------
    title_block("PART D - Sample Image Visualization")
    sample_plot_path = NOTEBOOKS_DIR / "sample_comparison.png"
    create_sample_comparison_figure(sample_plot_path)

    title_block("Done")
    print("Exploration script completed.")


if __name__ == "__main__":
    main()
