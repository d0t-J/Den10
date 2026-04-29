"""Dental detection post-processing and structuring helpers.

This module expects detections in the format:
[
  {
        "class_id": int,
        "class_name": str,
        "confidence": float,
        "bbox": [x1, y1, x2, y2]
  }
]
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple


# Keep repository paths consistent with the project layout.
REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = REPO_ROOT / "outputs"

CONFIDENCE_THRESHOLD = 0.6
CLASS_CONFIDENCE_THRESHOLDS = {
    "Filling": 0.30,
}
FILLING_CLASS_NAME = "Filling"
FILLING_CONFIDENCE_THRESHOLD = 0.0
FILLING_IOU_THRESHOLD = 0.95
IOU_THRESHOLD = 0.5


def _bbox_center(box: List[float]) -> Tuple[float, float]:
    """Compute center coordinates for [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _normalize_detection(det: Dict[str, Any]) -> Dict[str, Any]:
    """Return a normalized detection dictionary with numeric values and center."""
    bbox = [float(v) for v in det["bbox"]]
    cx, cy = _bbox_center(bbox)

    normalized = {
        "class_id": int(det["class_id"]),
        "class_name": str(det["class_name"]),
        "confidence": float(det["confidence"]),
        "bbox": bbox,
        "center": [round(cx, 2), round(cy, 2)],
    }
    return normalized


def compute_iou(box1: List[float], box2: List[float]) -> float:
    """Compute Intersection over Union (IoU) between two boxes."""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2

    inter_x1 = max(x1_min, x2_min)
    inter_y1 = max(y1_min, y2_min)
    inter_x2 = min(x1_max, x2_max)
    inter_y2 = min(y1_max, y2_max)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area1 = max(0.0, x1_max - x1_min) * max(0.0, y1_max - y1_min)
    area2 = max(0.0, x2_max - x2_min) * max(0.0, y2_max - y2_min)
    union_area = area1 + area2 - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def filter_low_confidence(
    detections: List[Dict[str, Any]], threshold: float = CONFIDENCE_THRESHOLD
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split detections into kept and low-confidence sets."""
    return filter_low_confidence_by_class(
        detections,
        default_threshold=threshold,
        class_thresholds={},
    )


def filter_low_confidence_by_class(
    detections: List[Dict[str, Any]],
    default_threshold: float = CONFIDENCE_THRESHOLD,
    class_thresholds: Dict[str, float] | None = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split detections into kept and low-confidence sets using class thresholds."""
    kept: List[Dict[str, Any]] = []
    low_confidence: List[Dict[str, Any]] = []
    thresholds = class_thresholds or {}

    for det in detections:
        normalized = _normalize_detection(det)
        class_name = normalized["class_name"]
        threshold = thresholds.get(class_name, default_threshold)
        if class_name == FILLING_CLASS_NAME:
            threshold = min(threshold, FILLING_CONFIDENCE_THRESHOLD)
        if normalized["confidence"] < threshold:
            low_confidence.append(normalized)
        else:
            kept.append(normalized)

    return kept, low_confidence


def remove_overlaps(
    detections: List[Dict[str, Any]],
    iou_threshold: float = IOU_THRESHOLD,
    class_iou_thresholds: Dict[str, float] | None = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Remove overlapping detections by keeping highest-confidence candidates."""
    if not detections:
        return [], 0

    selected: List[Dict[str, Any]] = []
    removed_duplicates = 0
    thresholds = class_iou_thresholds or {}

    by_class: Dict[str, List[Dict[str, Any]]] = {}
    for det in detections:
        class_name = str(det["class_name"])
        by_class.setdefault(class_name, []).append(det)

    for class_name, class_detections in by_class.items():
        # Greedy NMS stays class-aware so one class cannot suppress another.
        candidates = sorted(
            class_detections, key=lambda d: d["confidence"], reverse=True
        )
        class_iou_threshold = thresholds.get(
            class_name,
            FILLING_IOU_THRESHOLD
            if class_name == FILLING_CLASS_NAME
            else iou_threshold,
        )

        while candidates:
            best = candidates.pop(0)
            selected.append(best)

            remaining: List[Dict[str, Any]] = []
            for det in candidates:
                iou = compute_iou(best["bbox"], det["bbox"])
                if iou > class_iou_threshold:
                    removed_duplicates += 1
                else:
                    remaining.append(det)
            candidates = remaining

    return selected, removed_duplicates


def sort_by_position(detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sort detections from left to right using bbox center x-coordinate."""
    return sorted(detections, key=lambda d: d["center"][0])


def count_classes(detections: List[Dict[str, Any]]) -> Dict[str, int]:
    """Count remaining detections by class_name."""
    counts = Counter(det["class_name"] for det in detections)
    return dict(counts)


def structure_detections(
    detections: List[Dict[str, Any]],
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    iou_threshold: float = IOU_THRESHOLD,
    class_thresholds: Dict[str, float] | None = None,
) -> Dict[str, Any]:
    """Build structured detection output for downstream reasoning/reporting."""
    filtered, low_confidence = filter_low_confidence_by_class(
        detections,
        default_threshold=confidence_threshold,
        class_thresholds=class_thresholds or CLASS_CONFIDENCE_THRESHOLDS,
    )
    deduped, removed_duplicates = remove_overlaps(
        filtered,
        iou_threshold,
        class_iou_thresholds={FILLING_CLASS_NAME: FILLING_IOU_THRESHOLD},
    )
    teeth = sort_by_position(deduped)
    counts = count_classes(teeth)

    return {
        "teeth": teeth,
        "counts": counts,
        "low_confidence": low_confidence,
        "removed_duplicates": removed_duplicates,
    }
