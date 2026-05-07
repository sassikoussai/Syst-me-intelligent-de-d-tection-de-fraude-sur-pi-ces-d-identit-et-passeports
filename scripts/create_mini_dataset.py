"""
Create a small, balanced subset of FantasyID for fast experiments.

This script:
1) Samples a target number of images from train and test splits.
2) Tries to balance bonafide and attack classes.
3) Copies selected images to a new mini dataset folder.
4) Copies matching JSON annotation files when present.
"""

from pathlib import Path
import random
import shutil


# Reproducible sampling so you get the same subset each run.
random.seed(42)

# Original extracted dataset (through the organized data path).
SRC_ROOT = Path(r"E:/0/computer vision/FantasyID/data/FantasyID")

# New smaller dataset that will be created.
DST_ROOT = Path(r"E:/0/computer vision/FantasyID/data/FantasyID_mini")

# Requested sample sizes.
TARGET_COUNTS = {
    "train": 250,
    "test": 50,
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(split_folder: Path):
    """Return all image files found recursively in a split folder."""
    return [
        path
        for path in split_folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def split_by_class(paths):
    """Split image paths into bonafide and attack groups."""
    bonafide = [p for p in paths if "bonafide" in p.parts]
    attack = [p for p in paths if "attack" in p.parts]
    return bonafide, attack


def sample_balanced(paths, total_needed):
    """
    Sample images with an approximate 50/50 class balance.

    If one class has fewer files, fill the remaining quota from the other class.
    """
    bonafide, attack = split_by_class(paths)

    n_bonafide = min(len(bonafide), total_needed // 2)
    n_attack = min(len(attack), total_needed - n_bonafide)

    picked = n_bonafide + n_attack
    if picked < total_needed:
        remaining = total_needed - picked
        extra_b = min(remaining, len(bonafide) - n_bonafide)
        n_bonafide += extra_b
        remaining -= extra_b
        n_attack += min(remaining, len(attack) - n_attack)

    sampled = random.sample(bonafide, n_bonafide) + random.sample(attack, n_attack)
    random.shuffle(sampled)
    return sampled


def copy_images_and_json(selected_images, split_name):
    """Copy sampled images and matching JSON files into the mini dataset."""
    for img_path in selected_images:
        relative = img_path.relative_to(SRC_ROOT / split_name)
        target_img = DST_ROOT / split_name / relative
        target_img.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, target_img)

        json_source = img_path.with_suffix(".json")
        if json_source.exists():
            json_target = target_img.with_suffix(".json")
            shutil.copy2(json_source, json_target)


def main():
    if not SRC_ROOT.exists():
        raise FileNotFoundError(f"Dataset folder not found: {SRC_ROOT}")

    # Clean old mini dataset so reruns stay consistent.
    if DST_ROOT.exists():
        shutil.rmtree(DST_ROOT)

    for split_name, wanted_count in TARGET_COUNTS.items():
        split_folder = SRC_ROOT / split_name
        if not split_folder.exists():
            print(f"[WARN] Split folder does not exist, skipping: {split_folder}")
            continue

        all_images = list_images(split_folder)
        if not all_images:
            print(f"[WARN] No images found in: {split_folder}")
            continue

        final_count = min(wanted_count, len(all_images))
        selected = sample_balanced(all_images, final_count)
        copy_images_and_json(selected, split_name)

        bonafide_count = sum(1 for p in selected if "bonafide" in p.parts)
        attack_count = sum(1 for p in selected if "attack" in p.parts)
        print(
            f"{split_name}: selected {len(selected)} images "
            f"(bonafide={bonafide_count}, attack={attack_count})"
        )

    print(f"Mini dataset created at: {DST_ROOT}")


if __name__ == "__main__":
    main()
