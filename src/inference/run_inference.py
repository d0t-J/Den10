"""Run YOLOv8 inference and hand off audit persistence to reporting."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image
from ultralytics import YOLO  # type: ignore


REPO_ROOT = Path(__file__).resolve().parents[2]

try:
    from src.reasoning.structure import (
        CLASS_CONFIDENCE_THRESHOLDS,
        structure_detections,
    )
    from src.reasoning.analyze import analyze_structure
    from src.reporting import build_audit_payload, save_audit_report
    from src.utils.experiment_paths import resolve_experiment_paths
except ModuleNotFoundError:
    # Allow direct script execution: python src/inference/run_inference.py ...
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from src.reasoning.structure import (
        CLASS_CONFIDENCE_THRESHOLDS,
        structure_detections,
    )
    from src.reasoning.analyze import analyze_structure
    from src.reporting import build_audit_payload, save_audit_report
    from src.utils.experiment_paths import resolve_experiment_paths


VISUALIZATION_DIR = REPO_ROOT / "outputs" / "visualizations"
SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASS_NAMES = {
    0: "Incisor",
    1: "Canine",
    2: "Premolar",
    3: "Molar",
    4: "Filling",
}

_MODEL: YOLO | None = None


def load_model(model_path: Path) -> YOLO:
    """Load a trained YOLOv8 model from disk."""
    if model_path is None:
        raise ValueError("model_path is required")
    if not model_path.exists():
        raise FileNotFoundError(f"Model weights not found: {model_path}")
    return YOLO(str(model_path))


def run_inference(image_path: str | Path) -> tuple[List[Dict[str, Any]], Any]:
    """Run inference for a single image and return detections and raw result."""
    global _MODEL

    if _MODEL is None:
        raise RuntimeError("Model must be loaded explicitly before running inference")

    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    results = _MODEL.predict(source=str(image_path), verbose=False)
    if not results:
        return [], None

    result = results[0]
    detections: List[Dict[str, Any]] = []

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detections.append(
                {
                    "class_id": class_id,
                    "class_name": CLASS_NAMES.get(class_id, f"class_{class_id}"),
                    "confidence": confidence,
                    "bbox": [x1, y1, x2, y2],
                }
            )

    # Apply Filling-specific lightweight spatial + confidence filter:
    # - enforce Filling confidence >= 0.30
    # - keep a Filling only if its bbox center lies inside any tooth bbox
    detections = _filter_fillings_by_parent_tooth(detections, filling_conf=0.30)

    return detections, result


def _filter_fillings_by_parent_tooth(
    detections: List[Dict[str, Any]], filling_conf: float = 0.30
) -> List[Dict[str, Any]]:
    """Return detections keeping only Fillings that satisfy confidence and
    spatial-in-tooth constraint. Tooth classes: 0-3.

    Lightweight: checks Filling bbox center inside a tooth bbox and enforces
    a minimum confidence + max Filling/Tooth area ratio.
    """
    max_area_ratio = 0.20
    tooth_ids = {0, 1, 2, 3}
    tooth_boxes: List[List[float]] = []
    for d in detections:
        cid = d.get("class_id")
        if cid in tooth_ids:
            tooth_boxes.append([float(v) for v in d["bbox"]])

    if not tooth_boxes:
        # No teeth detected — be conservative and drop Fillings (they lack context).
        return [d for d in detections if int(d.get("class_id", -1)) != 4]

    def center_inside(bbox: List[float], parent: List[float]) -> bool:
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        return parent[0] <= cx <= parent[2] and parent[1] <= cy <= parent[3]

    def bbox_area(bbox: List[float]) -> float:
        return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])

    out: List[Dict[str, Any]] = []
    for d in detections:
        cid = int(d.get("class_id", -1))
        if cid == 4:
            conf = float(d.get("confidence", 0.0))
            if conf < filling_conf:
                continue
            bbox = [float(v) for v in d["bbox"]]
            filling_area = bbox_area(bbox)

            # Find the tightest parent tooth that contains the Filling center.
            parent_candidates = [p for p in tooth_boxes if center_inside(bbox, p)]
            if not parent_candidates:
                continue

            parent = min(parent_candidates, key=bbox_area)
            tooth_area = bbox_area(parent)
            if tooth_area <= 0.0:
                continue

            area_ratio = filling_area / tooth_area

            if area_ratio > max_area_ratio:
                if conf < 0.55:
                    continue

            out.append(d)
        else:
            out.append(d)

    return out


def save_visualization(
    result: Any,
    image_path: str | Path,
    artifact_name: str | None = None,
    visualizations_dir: Path | None = None,
) -> Path:
    """Save an annotated prediction image to visualizations_dir (or default)."""
    if result is None:
        raise ValueError("No inference result to visualize.")

    target_dir = (
        Path(visualizations_dir)
        if visualizations_dir is not None
        else VISUALIZATION_DIR
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    image_path = Path(image_path)

    annotated = result.plot()
    if annotated.ndim == 3 and annotated.shape[2] == 3:
        annotated = annotated[:, :, ::-1]

    output_stem = artifact_name or image_path.stem
    output_path = target_dir / f"{output_stem}_pred{image_path.suffix}"
    Image.fromarray(annotated).save(output_path)
    return output_path


def _collect_image_paths(path: Path) -> List[Path]:
    if path.is_file():
        return [path]

    image_paths = [
        candidate
        for candidate in sorted(path.rglob("*"))
        if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    ]
    return image_paths


def _artifact_name_for_path(image_path: Path, base_dir: Path | None = None) -> str:
    if base_dir is None:
        return image_path.stem

    try:
        relative_path = image_path.resolve().relative_to(base_dir.resolve())
    except Exception:
        return image_path.stem

    parts = list(relative_path.with_suffix("").parts)
    return "__".join(parts) if parts else image_path.stem


def process_image(
    image_path: str | Path,
    artifact_name: str | None = None,
    experiment_paths: dict | None = None,
) -> Dict[str, Any]:
    """Run the full one-image pipeline and return the audit payload plus artifact paths."""
    image_path = Path(image_path)
    global _MODEL

    if experiment_paths is None:
        raise ValueError("experiment_paths is required to load model weights")

    weights_dir = experiment_paths.get("weights_dir")
    if weights_dir is None:
        raise ValueError("experiment_paths must include weights_dir")

    model_path = Path(weights_dir) / "best.pt"
    if _MODEL is None:
        _MODEL = load_model(model_path=model_path)

    detections, result = run_inference(image_path)
    structured_detection = structure_detections(
        detections,
        class_thresholds=CLASS_CONFIDENCE_THRESHOLDS,
    )
    analysis = analyze_structure(structured_detection)
    timestamp_utc = datetime.now(timezone.utc).isoformat()
    artifact_name = artifact_name or image_path.stem
    visualizations_dir = experiment_paths.get("visualizations_dir")
    audits_dir = experiment_paths.get("audits_dir")

    planned_visualization_path = (
        Path(visualizations_dir)
        if visualizations_dir is not None
        else VISUALIZATION_DIR
    ) / f"{artifact_name}_pred{image_path.suffix}"
    audit_payload = build_audit_payload(
        image_path=image_path,
        raw_detections=detections,
        structured=structured_detection,
        analysis=analysis,
        visualization_path=planned_visualization_path,
        model_path=model_path,
        timestamp_utc=timestamp_utc,
        artifact_name=artifact_name,
    )
    report_path = save_audit_report(
        image_path=image_path,
        raw_detections=detections,
        structured=structured_detection,
        analysis=analysis,
        visualization_path=planned_visualization_path,
        model_path=model_path,
        timestamp_utc=timestamp_utc,
        artifact_name=artifact_name,
        audits_dir=audits_dir,
    )
    visualization_path = save_visualization(
        result,
        image_path,
        artifact_name=artifact_name,
        visualizations_dir=visualizations_dir,
    )

    return {
        "audit": audit_payload,
        "report_path": report_path,
        "visualization_path": visualization_path,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLOv8 inference on one image or a folder and save audit artifacts."
    )
    parser.add_argument("path", help="Path to an input image or a folder of images")
    parser.add_argument(
        "--experiment-name",
        required=True,
        help="Experiment name (required) that determines experiment output root",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target_path = Path(args.path)

    paths = resolve_experiment_paths(args.experiment_name)

    if not target_path.exists():
        raise FileNotFoundError(f"Input path not found: {target_path}")

    image_paths = _collect_image_paths(target_path)
    if not image_paths:
        raise ValueError(f"No supported image files found at: {target_path}")

    for index, image_path in enumerate(image_paths, start=1):
        result = process_image(image_path, experiment_paths=paths)
        audit = result["audit"]
        report_path = result["report_path"]
        visualization_path = result["visualization_path"]

        print(json.dumps(audit, indent=2))
        print(f"Saved report to: {report_path}")
        print(f"Saved visualization to: {visualization_path}")
        if len(image_paths) > 1:
            print(f"Processed {index}/{len(image_paths)}: {image_path}")


if __name__ == "__main__":
    main()
