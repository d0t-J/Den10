"""Evaluation report persistence for the Den10 pipeline.

This module is IO-only except for payload formatting.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


REPO_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = REPO_ROOT / "outputs" / "reports" / "evaluation"
SCHEMA_VERSION = "den10.eval.v1"


def build_evaluation_payload(
    *,
    model_path: str | Path,
    data_config_path: str | Path,
    split_reports: Dict[str, Dict[str, Any]],
    timestamp_utc: str | None = None,
) -> Dict[str, Any]:
    """Build a serializable evaluation summary for all requested splits."""
    timestamp = timestamp_utc or datetime.now(timezone.utc).isoformat()
    split_names = sorted(split_reports.keys())

    return {
        "schema_version": SCHEMA_VERSION,
        "metadata": {
            "model_path": str(Path(model_path)),
            "data_config_path": str(Path(data_config_path)),
            "timestamp_utc": timestamp,
            "splits": split_names,
        },
        "splits": split_reports,
    }


def normalize_metric_keys(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Return a metric dict with both raw and normalized YOLO summary keys preserved."""
    normalized: Dict[str, Any] = dict(metrics)

    key_map = {
        "metrics/precision(B)": "precision",
        "metrics/recall(B)": "recall",
        "metrics/mAP50(B)": "map50",
        "metrics/mAP50-95(B)": "map50_95",
        "metrics/mAP50-95(M)": "map50_95",
    }
    for raw_key, normalized_key in key_map.items():
        if raw_key in metrics and normalized_key not in normalized:
            normalized[normalized_key] = metrics[raw_key]

    return normalized


def save_evaluation_report(
    *,
    payload: Dict[str, Any],
    filename: str = "evaluation_report.json",
    evaluation_dir: Path | None = None,
) -> Path:
    """Save a combined evaluation report and return its file path."""
    target_dir = Path(evaluation_dir) if evaluation_dir is not None else EVALUATION_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    report_path = target_dir / filename
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return report_path


def save_split_evaluation_report(
    *,
    payload: Dict[str, Any],
    split_name: str,
    evaluation_dir: Path | None = None,
) -> Path:
    """Save a per-split evaluation report and return its file path."""
    target_dir = Path(evaluation_dir) if evaluation_dir is not None else EVALUATION_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    report_path = target_dir / f"{split_name}_evaluation.json"
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return report_path
