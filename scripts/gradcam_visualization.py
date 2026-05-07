"""
STEP 7 - GradCAM Visualization for YOLOv8.

GradCAM (Gradient-weighted Class Activation Mapping) is a technique that shows
WHERE in the image the model is "looking" to make its decision.
It creates a heatmap overlaid on the image:
- RED zones = model pays most attention here
- BLUE zones = model ignores these areas
This helps us understand and trust the model's decisions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from pytorch_grad_cam import GradCAM
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
MODEL_PATH = PROJECT_ROOT / "runs" / "fantasyid_yolov8n" / "weights" / "best.pt"
TEST_IMAGES_DIR = PROJECT_ROOT / "yolo_dataset" / "images" / "test"
TEST_LABELS_DIR = PROJECT_ROOT / "yolo_dataset" / "labels" / "test"
OUTPUT_PATH = NOTEBOOKS_DIR / "gradcam_results.png"

CLASS_NAMES = {
    0: "face_manipulation",
    1: "text_manipulation",
}


@dataclass
class SampleInfo:
    image_path: Path
    category_title: str
    expected_type: str  # "real", "face", "text"


def safe_print(text: str) -> None:
    """Print safely on terminals with limited unicode support."""
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode("ascii", errors="replace").decode("ascii"))


class YoloForwardWrapper(nn.Module):
    """
    Wrap YOLO detection model so GradCAM receives a Tensor output.

    Ultralytics forward returns a tuple in this setup. GradCAM expects a tensor
    output it can backpropagate through, so we expose only the first tensor
    [B, C, N].
    """

    def __init__(self, det_model: nn.Module):
        super().__init__()
        self.det_model = det_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Important: train() mode returns a dict with raw tensors that keep gradients.
        # In eval() mode, YOLO returns post-processed outputs detached from autograd.
        self.det_model.train()
        out = self.det_model(x)
        if isinstance(out, dict) and "scores" in out:
            return out["scores"]  # shape [B, num_classes, N]
        if isinstance(out, (tuple, list)):
            return out[0]
        return out


class DetectionClassTarget:
    """
    Custom GradCAM target for YOLO detection output.

    Output tensor shape here is [B, num_classes, N].

    We build a scalar objective by taking the maximum score of a chosen class
    over all candidate locations.
    """

    def __init__(self, class_id: int | None = None):
        self.class_id = class_id

    def __call__(self, model_output: torch.Tensor) -> torch.Tensor:
        # GradCAM may pass [B, C, N] or [C, N]. Support both safely.
        if model_output.ndim == 3:
            if self.class_id is None:
                return model_output.max()
            class_channel = int(self.class_id)
            return model_output[:, class_channel, :].max()
        if model_output.ndim == 2:
            if self.class_id is None:
                return model_output.max()
            class_channel = int(self.class_id)
            return model_output[class_channel, :].max()
        return model_output.max()


def list_test_images() -> List[Path]:
    """Collect test images."""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return [p for p in TEST_IMAGES_DIR.rglob("*") if p.is_file() and p.suffix.lower() in exts]


def parse_label_file(label_path: Path) -> List[Tuple[int, float, float, float, float]]:
    """Read YOLO label file and return list of (class, xc, yc, w, h)."""
    if not label_path.exists():
        return []
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    rows = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        rows.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
    return rows


def pick_six_images() -> List[SampleInfo]:
    """
    Pick:
      - 2 bonafide (empty labels)
      - 2 with face manipulation (class 0 present)
      - 2 with text manipulation (class 1 present, ideally text-only)
    """
    images = list_test_images()
    real, face, text = [], [], []

    for img in images:
        labels = parse_label_file(TEST_LABELS_DIR / f"{img.stem}.txt")
        classes = {row[0] for row in labels}
        if len(labels) == 0:
            real.append(img)
        if 0 in classes:
            face.append(img)
        if 1 in classes:
            text.append(img)

    # Prefer text-only samples for the text group if possible.
    text_only = [
        img for img in text
        if 0 not in {row[0] for row in parse_label_file(TEST_LABELS_DIR / f"{img.stem}.txt")}
    ]
    chosen_text = text_only[:2] if len(text_only) >= 2 else text[:2]

    selected = [
        SampleInfo(path, "REAL CARD", "real") for path in real[:2]
    ] + [
        SampleInfo(path, "FACE SWAP DETECTED", "face") for path in face[:2]
    ] + [
        SampleInfo(path, "TEXT MANIPULATION DETECTED", "text") for path in chosen_text
    ]

    if len(selected) < 6:
        raise RuntimeError("Could not find enough samples for 2 real + 2 face + 2 text.")
    return selected[:6]


def preprocess_for_gradcam(bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    """Resize to 640x640 and convert image to tensor [1,3,H,W] in [0,1]."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (640, 640), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    return tensor.to(device)


def decode_attention_location(cam_map: np.ndarray, image_shape: Tuple[int, int]) -> Tuple[int, int]:
    """Find highest-attention pixel in resized CAM, then map to original image size."""
    h, w = cam_map.shape
    y_idx, x_idx = np.unravel_index(np.argmax(cam_map), cam_map.shape)
    orig_h, orig_w = image_shape
    x = int((x_idx / max(1, w - 1)) * (orig_w - 1))
    y = int((y_idx / max(1, h - 1)) * (orig_h - 1))
    return x, y


def point_inside_any_gt_box(x: int, y: int, labels: List[Tuple[int, float, float, float, float]], img_w: int, img_h: int) -> bool:
    """Check if a point is inside at least one GT bbox (YOLO normalized labels)."""
    for _, xc, yc, bw, bh in labels:
        x1 = int((xc - bw / 2.0) * img_w)
        y1 = int((yc - bh / 2.0) * img_h)
        x2 = int((xc + bw / 2.0) * img_w)
        y2 = int((yc + bh / 2.0) * img_h)
        if x1 <= x <= x2 and y1 <= y <= y2:
            return True
    return False


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

    # Use one model instance dedicated to GradCAM (keeps gradients enabled)
    # and another separate instance for normal prediction calls.
    gradcam_model = YOLO(str(MODEL_PATH))
    predict_model = YOLO(str(MODEL_PATH))

    det_model = gradcam_model.model
    det_model.eval()
    # Ultralytics loads weights with requires_grad=False for inference speed.
    # GradCAM needs gradients, so we enable them explicitly.
    det_model.requires_grad_(True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    det_model.to(device)

    # PART A:
    # We target the last convolutional layer before the Detect head.
    # Why last conv layer?
    # - It contains high-level semantic features (what object/manipulation type).
    # - It still keeps enough spatial information (where in the image).
    target_layer = det_model.model[-2].cv2.conv
    wrapped_model = YoloForwardWrapper(det_model)

    selected = pick_six_images()

    fig, axes = plt.subplots(6, 3, figsize=(16, 28))
    fig.suptitle("GradCAM Visualization on FantasyID (Original | Heatmap | Overlay)", fontsize=16, y=0.995)

    for row_idx, sample in enumerate(selected):
        bgr = cv2.imread(str(sample.image_path))
        if bgr is None:
            raise RuntimeError(f"Could not read image: {sample.image_path}")
        h, w = bgr.shape[:2]

        # Run detector to get prediction status and confidence.
        pred = predict_model.predict(
            source=str(sample.image_path),
            conf=0.25,
            device=0 if torch.cuda.is_available() else "cpu",
            verbose=False,
        )[0]
        if len(pred.boxes) > 0:
            top_conf = float(pred.boxes.conf[0].item())
            top_cls = int(pred.boxes.cls[0].item())
            predicted_label = f"FAKE ({CLASS_NAMES.get(top_cls, f'class_{top_cls}')})"
        else:
            top_conf = 1.0 - 0.25  # confidence proxy for "no detection at threshold"
            predicted_label = "REAL (no manipulation detected)"
            top_cls = None

        input_tensor = preprocess_for_gradcam(bgr, device)

        # Use class-specific target for fake predictions, otherwise generic manipulation score.
        target = DetectionClassTarget(class_id=top_cls if top_cls in (0, 1) else None)
        with GradCAM(model=wrapped_model, target_layers=[target_layer]) as cam:
            grayscale_cam = cam(input_tensor=input_tensor, targets=[target])[0]

        # Build JET heatmap and overlay.
        cam_norm = (grayscale_cam - grayscale_cam.min()) / (grayscale_cam.max() - grayscale_cam.min() + 1e-8)
        cam_u8 = np.uint8(cam_norm * 255)
        heatmap_bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET)
        heatmap_bgr = cv2.resize(heatmap_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        overlay_bgr = cv2.addWeighted(bgr, 0.55, heatmap_bgr, 0.45, 0.0)

        # Determine highest-attention location and match with GT manipulation zone.
        att_x, att_y = decode_attention_location(cam_norm, (h, w))
        gt_labels = parse_label_file(TEST_LABELS_DIR / f"{sample.image_path.stem}.txt")
        inside_gt = point_inside_any_gt_box(att_x, att_y, gt_labels, w, h)

        if sample.expected_type == "real":
            match_text = "N/A (real card has no manipulation zone)"
        else:
            match_text = "YES" if inside_gt else "NO"

        safe_print(f"\nImage: {sample.image_path.name}")
        safe_print(f"- Predicted: {predicted_label}")
        safe_print(f"- Confidence: {top_conf:.3f}")
        safe_print(f"- Highest GradCAM attention: (x={att_x}, y={att_y})")
        safe_print(f"- Attention matches actual manipulation zone: {match_text}")

        # Convert for matplotlib.
        original_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)

        axes[row_idx, 0].imshow(original_rgb)
        axes[row_idx, 1].imshow(heatmap_rgb)
        axes[row_idx, 2].imshow(overlay_rgb)

        axes[row_idx, 0].set_title(f"{sample.category_title}\nOriginal: {sample.image_path.name}", fontsize=10)
        axes[row_idx, 1].set_title("GradCAM Heatmap (JET)", fontsize=10)
        axes[row_idx, 2].set_title("Overlay", fontsize=10)

        for col in range(3):
            axes[row_idx, col].axis("off")

    # PART C - Add colorbar (low -> high attention).
    norm = plt.Normalize(vmin=0.0, vmax=1.0)
    sm = plt.cm.ScalarMappable(cmap="jet", norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), fraction=0.015, pad=0.01)
    cbar.set_label("GradCAM Attention (Low -> High)")

    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.savefig(OUTPUT_PATH, dpi=150)
    plt.close()
    safe_print(f"\n[OK] Saved GradCAM grid: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
