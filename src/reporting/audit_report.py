"""Audit report persistence for the Den10 pipeline.

This module is IO-only except for payload formatting.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = REPO_ROOT / "outputs" / "reports"
AUDITS_DIR = REPORTS_DIR / "audits"
SCHEMA_VERSION = "den10.audit.v1"


def _as_serializable_path(path: str | Path | None) -> str | None:
    if path is None:
        return None
    return str(Path(path))


def build_audit_payload(
    *,
    image_path: str | Path,
    raw_detections: List[Dict[str, Any]],
    structured: Dict[str, Any],
    analysis: Dict[str, Any],
    visualization_path: str | Path | None,
    model_path: str | Path | None = None,
    timestamp_utc: str | None = None,
    artifact_name: str | None = None,
) -> Dict[str, Any]:
    """Build the stable per-image audit JSON contract."""
    timestamp = timestamp_utc or datetime.now(timezone.utc).isoformat()
    image_path_obj = Path(image_path)

    return {
        "schema_version": SCHEMA_VERSION,
        "metadata": {
            "image_path": str(image_path_obj),
            "image_name": image_path_obj.name,
            "image_stem": image_path_obj.stem,
            "artifact_name": artifact_name or image_path_obj.stem,
            "timestamp_utc": timestamp,
            "model_path": _as_serializable_path(model_path),
        },
        "raw_detections": raw_detections,
        "structured": structured,
        "analysis": analysis,
        "visualization": _as_serializable_path(visualization_path),
    }


def save_audit_report(
    *,
    image_path: str | Path,
    raw_detections: List[Dict[str, Any]],
    structured: Dict[str, Any],
    analysis: Dict[str, Any],
    visualization_path: str | Path | None,
    model_path: str | Path | None = None,
    timestamp_utc: str | None = None,
    artifact_name: str | None = None,
    audits_dir: Path | None = None,
) -> Path:
    """Save one audit JSON file per image and return its path."""
    target_dir = Path(audits_dir) if audits_dir is not None else AUDITS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    payload = build_audit_payload(
        image_path=image_path,
        raw_detections=raw_detections,
        structured=structured,
        analysis=analysis,
        visualization_path=visualization_path,
        model_path=model_path,
        timestamp_utc=timestamp_utc,
        artifact_name=artifact_name,
    )

    report_stem = artifact_name or Path(image_path).stem
    report_path = target_dir / f"{report_stem}_audit.json"
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return report_path
