"""Conservative dental reasoning over structured detections.

Pure functions only: no file writes, no printing, no model calls.
"""

from __future__ import annotations

from statistics import median
from typing import Any, Dict, List


def _center_x(det: Dict[str, Any]) -> float:
    """Return center x from `center` if present, otherwise compute from bbox."""
    center = det.get("center")
    if isinstance(center, list) and len(center) >= 1:
        return float(center[0])

    bbox = det.get("bbox", [0.0, 0.0, 0.0, 0.0])
    if isinstance(bbox, list) and len(bbox) == 4:
        return (float(bbox[0]) + float(bbox[2])) / 2.0
    return 0.0


def summarize_confidence(structured_output: Dict[str, Any]) -> Dict[str, Any]:
    """Summarize high/medium/low confidence counts and a conservative reliability label."""
    teeth = structured_output.get("teeth", []) or []
    low_confidence = structured_output.get("low_confidence", []) or []

    high = 0
    medium = 0
    for det in teeth:
        conf = float(det.get("confidence", 0.0))
        if conf >= 0.85:
            high += 1
        else:
            medium += 1

    low = len(low_confidence)
    total = high + medium + low

    if total == 0:
        reliability = "insufficient_evidence"
    else:
        low_ratio = low / total
        if low_ratio >= 0.35:
            reliability = "low"
        elif low_ratio >= 0.15:
            reliability = "moderate"
        else:
            reliability = "high"

    return {
        "high": int(high),
        "medium": int(medium),
        "low": int(low),
        "reliability": reliability,
    }


def detect_gap_flags(structured_output: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return candidate spacing-gap flags, not missing-tooth decisions."""
    teeth = structured_output.get("teeth", []) or []
    if len(teeth) < 3:
        return []

    ordered = sorted(teeth, key=_center_x)
    gaps: List[float] = []
    for i in range(len(ordered) - 1):
        dx = _center_x(ordered[i + 1]) - _center_x(ordered[i])
        if dx > 0:
            gaps.append(dx)

    if len(gaps) < 2:
        return []

    baseline = median(gaps)
    if baseline <= 0:
        return []

    threshold = baseline * 1.8
    flags: List[Dict[str, Any]] = []

    for i in range(len(ordered) - 1):
        left = ordered[i]
        right = ordered[i + 1]
        gap_x = _center_x(right) - _center_x(left)
        if gap_x > threshold:
            flags.append(
                {
                    "type": "candidate_spacing_gap",
                    "severity": "soft",
                    "between": {
                        "left_class": str(left.get("class_name", "unknown")),
                        "right_class": str(right.get("class_name", "unknown")),
                    },
                    "gap_x": round(float(gap_x), 3),
                    "baseline_gap_x": round(float(baseline), 3),
                    "ratio": round(float(gap_x / baseline), 3),
                    "note": "Spacing anomaly only; not a missing-tooth decision.",
                }
            )

    return flags


def analyze_structure(structured_output: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze structured detections into conservative, audit-friendly reasoning output."""
    teeth = structured_output.get("teeth", []) or []
    counts = structured_output.get("counts", {}) or {}
    low_confidence = structured_output.get("low_confidence", []) or []
    removed_duplicates = int(structured_output.get("removed_duplicates", 0))

    confidence_summary = summarize_confidence(structured_output)
    gap_flags = detect_gap_flags(structured_output)

    structure_flags: List[Dict[str, Any]] = []
    notes: List[str] = []

    if removed_duplicates > 0:
        structure_flags.append(
            {
                "type": "duplicate_overlap_cleanup_applied",
                "severity": "info",
                "value": removed_duplicates,
            }
        )

    if len(low_confidence) > 0:
        structure_flags.append(
            {
                "type": "low_confidence_detections_present",
                "severity": "soft",
                "value": len(low_confidence),
            }
        )

    if len(teeth) < 4:
        structure_flags.append(
            {
                "type": "limited_visible_region",
                "severity": "soft",
                "value": len(teeth),
            }
        )

    if gap_flags:
        notes.append(
            "Detected spacing anomalies are candidates only, not missing-tooth claims."
        )

    if not teeth:
        notes.append("No high-confidence teeth were retained for structural reasoning.")

    notes.append("No hard upper/lower arch split is inferred from a single image.")
    notes.append("Preserve raw and low-confidence detections for auditability.")

    return {
        "total_teeth": int(len(teeth)),
        "class_counts": {str(k): int(v) for k, v in counts.items()},
        "confidence_summary": confidence_summary,
        "gap_flags": gap_flags,
        "structure_flags": structure_flags,
        "notes": notes,
    }
