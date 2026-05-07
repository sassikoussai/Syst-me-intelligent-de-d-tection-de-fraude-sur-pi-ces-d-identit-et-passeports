"""
STEP 9 - Web interface for model testing with Gradio.

Gradio is a Python library that creates simple web interfaces for ML models.
It runs locally on your computer and opens automatically in your browser.
No web development knowledge needed - pure Python!
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import cv2
import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image
from ultralytics import YOLO

try:
    from date_ocr_check import analyze_expiry_from_image
except ImportError:
    from scripts.date_ocr_check import analyze_expiry_from_image

# -----------------------------------------------------------------------------
# Project context
# -----------------------------------------------------------------------------
# Model: YOLOv8n trained on FantasyID
# Requested model path from user:
#   D:/fantasyid_project/runs/fantasyid_yolov8n/weights/best.pt
# Local fallback for this workspace:
#   <project>/runs/fantasyid_yolov8n/weights/best.pt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUESTED_MODEL_PATH = Path("D:/fantasyid_project/runs/fantasyid_yolov8n/weights/best.pt")
LOCAL_MODEL_PATH = PROJECT_ROOT / "runs" / "fantasyid_yolov8n" / "weights" / "best.pt"
DATA_ROOT = PROJECT_ROOT / "data" / "FantasyID_mini"
TEMP_DIR = PROJECT_ROOT / "notebooks" / "interface_outputs"
TEMP_DIR.mkdir(parents=True, exist_ok=True)


def resolve_model_path() -> Path:
    """Return requested model path if it exists, else local fallback."""
    if REQUESTED_MODEL_PATH.exists():
        return REQUESTED_MODEL_PATH
    return LOCAL_MODEL_PATH


MODEL_PATH = resolve_model_path()
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found.\n"
        f"- Tried requested path: {REQUESTED_MODEL_PATH}\n"
        f"- Tried local fallback: {LOCAL_MODEL_PATH}\n"
        f"Please check your trained weights path."
    )

MODEL = YOLO(str(MODEL_PATH))
print("✅ Model loaded successfully!")


CLASS_STYLES = {
    0: {"name": "FACE MANIPULATION", "color": (255, 0, 0)},      # RED in RGB
    1: {"name": "TEXT MANIPULATION", "color": (255, 165, 0)},     # ORANGE in RGB
}


def _risk_from_detections(detections: List[dict]) -> Tuple[str, str]:
    """
    Risk Level logic:
      - No detection -> LOW -> "Document appears authentic"
      - 1 detection with confidence < 0.7 -> MEDIUM -> "Manual verification recommended"
      - 1 detection with confidence >= 0.7 -> HIGH -> "Document likely fraudulent"
      - 2+ detections -> HIGH -> "Multiple manipulations detected, reject document"
    """
    if len(detections) == 0:
        return "LOW", "Document appears authentic"
    if len(detections) >= 2:
        return "HIGH", "Multiple manipulations detected, reject document"
    conf = detections[0]["confidence"]
    if conf < 0.7:
        return "MEDIUM", "Manual verification recommended"
    return "HIGH", "Document likely fraudulent"


def _build_details_text(verdict: str, detections: List[dict], expiry_info: dict) -> str:
    """Build structured analysis report text block."""
    face_dets = [d for d in detections if d["class_id"] == 0]
    text_dets = [d for d in detections if d["class_id"] == 1]
    risk_level, recommendation = _risk_from_detections(detections)

    def block_for(label: str, items: List[dict]) -> List[str]:
        if not items:
            return [f"{label}: NO"]
        top = max(items, key=lambda x: x["confidence"])
        loc = top["location"]
        return [
            f"{label}: YES",
            f"  -> Confidence: {top['confidence'] * 100:.2f}%",
            f"  -> Location: ({loc[0]}, {loc[1]}, {loc[2]}, {loc[3]})",
        ]

    lines = [
        "ANALYSIS REPORT",
        "-" * 37,
        f"Overall Result: {'AUTHENTIC' if 'AUTHENTIC' in verdict else 'FRAUD'}",
        f"Total detections: {len(detections)}",
        "",
        *block_for("Face Manipulation", face_dets),
        "",
        *block_for("Text Manipulation", text_dets),
        "",
        "Expiry Check:",
        f"  -> Status: {expiry_info.get('status', 'unclear').upper()}",
        f"  -> Found date strings: {expiry_info.get('found_dates', [])}",
        f"  -> Parsed valid date(s): {expiry_info.get('parsed_dates', [])}",
        f"  -> Note: {expiry_info.get('message', 'No expiry analysis message.')}",
        "",
        f"Risk Level: {risk_level}",
        f"Recommendation: {recommendation}",
    ]
    return "\n".join(lines)


def _draw_detections(image_rgb: np.ndarray, detections: List[dict]) -> np.ndarray:
    """Draw colored bounding boxes and labels on RGB image."""
    out = image_rgb.copy()
    for det in detections:
        x1, y1, x2, y2 = det["location"]
        cls_id = det["class_id"]
        style = CLASS_STYLES.get(cls_id, {"name": f"CLASS {cls_id}", "color": (255, 255, 0)})
        color = style["color"]
        label = f"{style['name']} {det['confidence'] * 100:.1f}%"

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
        cv2.putText(
            out,
            label,
            (x1, max(24, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )
    return out


def analyze_id_card(image: Image.Image, confidence_threshold: float):
    """
    Core prediction function.
    Inputs:
      - image: PIL image from uploader
      - confidence_threshold: 0.1 to 0.9

    Returns:
      - annotated_image
      - verdict textbox update
      - detailed report text
    """
    if image is None:
        return None, gr.update(value="Please upload an image first."), "No analysis performed."

    image_rgb = np.array(image.convert("RGB"))

    # Run YOLO inference with user-selected confidence threshold.
    pred = MODEL.predict(
        source=image_rgb,
        conf=float(confidence_threshold),
        device=0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu",
        verbose=False,
    )[0]

    detections: List[dict] = []
    for box in pred.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int).tolist()
        conf = float(box.conf[0].item())
        cls_id = int(box.cls[0].item())
        detections.append(
            {
                "class_id": cls_id,
                "confidence": conf,
                "location": [x1, y1, x2, y2],
            }
        )

    annotated = _draw_detections(image_rgb, detections)
    if len(detections) == 0:
        verdict = "✅ AUTHENTIC"
        verdict_update = gr.update(value=verdict, elem_classes=["verdict-auth"])
    else:
        verdict = "🚨 FRAUD DETECTED"
        verdict_update = gr.update(value=verdict, elem_classes=["verdict-fraud"])

    expiry_info = analyze_expiry_from_image(image_rgb=image_rgb, detections=detections)
    details_text = _build_details_text(verdict, detections, expiry_info)
    return annotated, verdict_update, details_text


def _guess_ground_truth_from_name(file_path: Path) -> str:
    """Heuristic GT from filename pattern in this project."""
    name = file_path.stem.lower()
    if "__bonafide__" in name:
        return "AUTHENTIC"
    if "__attack__" in name:
        return "FRAUD"
    return "UNKNOWN"


def batch_test(files, confidence_threshold: float):
    """
    Batch test tab:
      - Analyze multiple images
      - Return table
      - Return downloadable CSV
      - Report accuracy if GT can be inferred from filename pattern
    """
    if not files:
        return pd.DataFrame(columns=["Image Name", "Verdict", "Face Fraud", "Text Fraud", "Confidence"]), None, "No files provided."

    rows = []
    correct = 0
    known = 0

    for file_item in files:
        # gr.Files may return file-like objects with .name, or plain paths.
        file_path = Path(file_item.name) if hasattr(file_item, "name") else Path(str(file_item))
        pil = Image.open(file_path).convert("RGB")
        rgb = np.array(pil)
        pred = MODEL.predict(
            source=rgb,
            conf=float(confidence_threshold),
            device=0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu",
            verbose=False,
        )[0]

        dets = []
        for box in pred.boxes:
            dets.append((int(box.cls[0].item()), float(box.conf[0].item())))

        face_scores = [c for cls, c in dets if cls == 0]
        text_scores = [c for cls, c in dets if cls == 1]
        verdict = "FRAUD" if len(dets) > 0 else "AUTHENTIC"
        top_conf = max([c for _, c in dets], default=0.0)

        gt = _guess_ground_truth_from_name(file_path)
        if gt in {"AUTHENTIC", "FRAUD"}:
            known += 1
            if gt == verdict:
                correct += 1

        rows.append(
            {
                "Image Name": file_path.name,
                "Verdict": verdict,
                "Face Fraud": "YES" if face_scores else "NO",
                "Text Fraud": "YES" if text_scores else "NO",
                "Confidence": round(top_conf, 4),
            }
        )

    df = pd.DataFrame(rows)

    csv_path = TEMP_DIR / f"batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=df.columns.tolist())
        writer.writeheader()
        writer.writerows(rows)

    if known > 0:
        accuracy = (correct / known) * 100.0
        summary = f"Processed {len(rows)} images. Ground-truth-known subset accuracy: {accuracy:.2f}% ({correct}/{known})."
    else:
        summary = f"Processed {len(rows)} images. Ground truth unknown, so accuracy cannot be computed."

    return df, str(csv_path), summary


def _collect_example_images() -> List[List[str]]:
    """Collect 6 example images with requested categories, with safe fallbacks."""
    examples: List[Path] = []

    def first_n(folder: Path, n: int) -> List[Path]:
        if not folder.exists():
            return []
        return sorted([p for p in folder.glob("*.jpg")])[:n]

    # Requested example pools.
    examples.extend(first_n(DATA_ROOT / "test" / "bonafide" / "iphone15", 2))
    examples.extend(first_n(DATA_ROOT / "test" / "attack" / "facedancer" / "iphone15", 2))
    examples.extend(first_n(DATA_ROOT / "test" / "attack" / "textdiffuserft_bfei" / "iphone15", 2))

    # Fallbacks if requested directories do not have enough files.
    if len(examples) < 6:
        fallback_dirs = [
            DATA_ROOT / "test" / "attack" / "facedancer" / "scan",
            DATA_ROOT / "test" / "attack" / "textdiffuserft_bfei" / "scan",
            DATA_ROOT / "test" / "attack" / "textdiffuserft_bfei" / "huawei",
            DATA_ROOT / "test" / "bonafide" / "huawei",
        ]
        for d in fallback_dirs:
            for p in first_n(d, 10):
                if p not in examples:
                    examples.append(p)
                if len(examples) >= 6:
                    break
            if len(examples) >= 6:
                break

    return [[str(p)] for p in examples[:6]]


CSS = """
#verdict_box textarea {
  font-size: 1.2rem !important;
  font-weight: 700 !important;
}
.verdict-auth textarea {
  background: #e8f8ee !important;
  color: #146c2e !important;
}
.verdict-fraud textarea {
  background: #fdeaea !important;
  color: #9b1c1c !important;
}
"""


with gr.Blocks(title="ID Card Fraud Detection") as interface:
    # ROW 1 - Header
    gr.Markdown("# 🔍 ID Card Fraud Detection System")
    gr.Markdown("### Powered by YOLOv8 | FantasyID Dataset")
    gr.Markdown("Upload an ID card or passport to check for digital manipulations.")

    with gr.Tabs():
        with gr.Tab("🔎 Single Test"):
            # ROW 2 - Main content
            with gr.Row():
                with gr.Column(scale=1):
                    input_image = gr.Image(
                        label="📤 Upload ID Card / Passport",
                        type="pil",
                        image_mode="RGB",
                        sources=["upload"],
                        format="png",
                    )
                    conf_slider = gr.Slider(
                        label="Detection Sensitivity",
                        minimum=0.1,
                        maximum=0.9,
                        step=0.05,
                        value=0.5,
                        info="Lower = more sensitive (more detections), Higher = more strict",
                    )
                    with gr.Row():
                        analyze_btn = gr.Button("Analyze", variant="primary")
                        clear_btn = gr.Button("Clear")

                with gr.Column(scale=1):
                    output_image = gr.Image(label="🔎 Analysis Result", type="numpy")
                    verdict_box = gr.Textbox(label="Verdict", elem_id="verdict_box")
                    details_box = gr.Textbox(label="📋 Detailed Report", lines=15)

            # ROW 3 - Examples
            gr.Examples(
                examples=_collect_example_images(),
                inputs=[input_image],
                label="Example images (click to load)",
            )

            analyze_btn.click(
                fn=analyze_id_card,
                inputs=[input_image, conf_slider],
                outputs=[output_image, verdict_box, details_box],
            )
            clear_btn.click(
                lambda: (None, gr.update(value=""), ""),
                inputs=[],
                outputs=[output_image, verdict_box, details_box],
            )

        with gr.Tab("📊 Batch Test"):
            batch_files = gr.Files(label="Upload multiple images", file_types=["image"])
            batch_conf = gr.Slider(
                label="Detection Sensitivity",
                minimum=0.1,
                maximum=0.9,
                step=0.05,
                value=0.5,
            )
            run_batch_btn = gr.Button("Run Batch Analysis", variant="primary")
            batch_table = gr.Dataframe(
                label="Batch Results",
                headers=["Image Name", "Verdict", "Face Fraud", "Text Fraud", "Confidence"],
                datatype=["str", "str", "str", "str", "number"],
            )
            batch_csv = gr.File(label="Download Results CSV")
            batch_summary = gr.Textbox(label="Batch Summary")

            run_batch_btn.click(
                fn=batch_test,
                inputs=[batch_files, batch_conf],
                outputs=[batch_table, batch_csv, batch_summary],
            )

    # ROW 4 - Footer
    with gr.Accordion("ℹ️ About this model", open=False):
        gr.Markdown(
            "- Model: YOLOv8n (nano)\n"
            "- Training data: FantasyID dataset (Idiap Research Institute)\n"
            "- Classes detected: Face manipulation, Text manipulation\n"
            "- Academic project - not for production use"
        )


if __name__ == "__main__":
    print("🚀 Interface running at: http://localhost:7860")
    print("Press CTRL+C to stop")
    interface.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,
        theme=gr.themes.Soft(),
        css=CSS,
    )
