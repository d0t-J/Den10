"""Trend tracking for Den10 project summaries.

Compares a current project_summary JSON against a baseline summary JSON
without recomputing metrics.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS_ROOT = REPO_ROOT / "outputs" / "reports"
SUMMARY_DIR = REPORTS_ROOT / "summaries"
TREND_DIR = REPORTS_ROOT / "trends"
DEFAULT_BASELINE = SUMMARY_DIR / "project_summary.json"
DEFAULT_JSON_OUTPUT = TREND_DIR / "trend_report.json"
DEFAULT_TEXT_OUTPUT = TREND_DIR / "trend_summary.txt"

SPLITS: Tuple[str, ...] = ("val", "test")
METRICS: Tuple[str, ...] = ("precision", "recall", "mAP50", "mAP50_95")
CLASS_METRICS: Tuple[str, ...] = ("precision", "recall")
ERROR_KEYS: Tuple[str, ...] = ("tp", "fp", "fn")


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Summary file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid summary payload (expected object): {path}")
    return payload


def _resolve_default_baseline(path: Path) -> Path:
    """Resolve default baseline with a conservative legacy fallback."""
    if path.exists():
        return path

    legacy = REPORTS_ROOT / "project_summary.json"
    if legacy.exists():
        return legacy

    return path


def _as_float(value: Any) -> float:
    return float(value)


def _as_int(value: Any) -> int:
    return int(value)


def _compute_delta(current: float, baseline: float) -> Dict[str, float | None]:
    abs_delta = current - baseline
    pct_delta = None if baseline == 0 else (abs_delta / baseline) * 100.0
    return {
        "absolute": abs_delta,
        "percent": pct_delta,
    }


def _compare_model_state(
    baseline: Dict[str, Any], current: Dict[str, Any]
) -> Dict[str, Any]:
    deltas: Dict[str, Any] = {}
    for split in SPLITS:
        deltas[split] = {}
        for metric in METRICS:
            base_value = _as_float(baseline["model_state"][split][metric])
            curr_value = _as_float(current["model_state"][split][metric])
            delta = _compute_delta(curr_value, base_value)
            deltas[split][metric] = {
                "baseline": base_value,
                "current": curr_value,
                "delta_absolute": delta["absolute"],
                "delta_percent": delta["percent"],
            }
    return deltas


def _compare_error_summary(
    baseline: Dict[str, Any], current: Dict[str, Any]
) -> Dict[str, Any]:
    deltas: Dict[str, Any] = {}
    for key in ERROR_KEYS:
        base_value = _as_int(baseline["error_summary"][key])
        curr_value = _as_int(current["error_summary"][key])
        delta = _compute_delta(float(curr_value), float(base_value))
        deltas[key] = {
            "baseline": base_value,
            "current": curr_value,
            "delta_absolute": int(delta["absolute"]),
            "delta_percent": delta["percent"],
        }
    return deltas


def _ordered_classes(
    baseline_classes: Dict[str, Any], current_classes: Dict[str, Any]
) -> List[str]:
    preferred_order = ["Incisor", "Canine", "Premolar", "Molar", "Filling"]
    extras = sorted(
        name
        for name in set(baseline_classes.keys()).union(current_classes.keys())
        if name not in preferred_order
    )
    return [
        name
        for name in preferred_order
        if name in baseline_classes or name in current_classes
    ] + extras


def _compare_class_performance(
    baseline: Dict[str, Any], current: Dict[str, Any]
) -> Dict[str, Any]:
    base_classes = baseline.get("class_performance", {})
    curr_classes = current.get("class_performance", {})

    if not isinstance(base_classes, dict) or not isinstance(curr_classes, dict):
        raise ValueError("class_performance must be an object in both summaries")

    class_deltas: Dict[str, Any] = {}
    for class_name in _ordered_classes(base_classes, curr_classes):
        class_deltas[class_name] = {}
        for metric in CLASS_METRICS:
            base_value = _as_float(base_classes.get(class_name, {}).get(metric, 0.0))
            curr_value = _as_float(curr_classes.get(class_name, {}).get(metric, 0.0))
            delta = _compute_delta(curr_value, base_value)
            class_deltas[class_name][metric] = {
                "baseline": base_value,
                "current": curr_value,
                "delta_absolute": delta["absolute"],
                "delta_percent": delta["percent"],
            }
    return class_deltas


def _delta_word(delta_value: float, *, higher_is_better: bool) -> str:
    if delta_value == 0:
        return "unchanged"
    improved = delta_value > 0 if higher_is_better else delta_value < 0
    return "improved" if improved else "regressed"


def _build_notes(deltas: Dict[str, Any]) -> List[str]:
    notes: List[str] = []

    for split in SPLITS:
        for metric in METRICS:
            delta_value = float(deltas["model_state"][split][metric]["delta_absolute"])
            state = _delta_word(delta_value, higher_is_better=True)
            notes.append(f"{split}.{metric} {state} ({delta_value:+.6f})")

    for key in ERROR_KEYS:
        delta_value = float(deltas["error_summary"][key]["delta_absolute"])
        higher_is_better = key == "tp"
        state = _delta_word(delta_value, higher_is_better=higher_is_better)
        notes.append(f"error_summary.{key} {state} ({delta_value:+.0f})")

    filling = deltas.get("class_performance", {}).get("Filling", {})
    if filling:
        for metric in CLASS_METRICS:
            delta_value = float(filling[metric]["delta_absolute"])
            state = _delta_word(delta_value, higher_is_better=True)
            notes.append(f"Filling.{metric} {state} ({delta_value:+.6f})")

    return notes


def compare_project_summaries(
    baseline_summary: Dict[str, Any], current_summary: Dict[str, Any]
) -> Dict[str, Any]:
    """Compare baseline and current project summaries into one compact report."""
    deltas = {
        "model_state": _compare_model_state(baseline_summary, current_summary),
        "error_summary": _compare_error_summary(baseline_summary, current_summary),
        "class_performance": _compare_class_performance(
            baseline_summary, current_summary
        ),
    }

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_metrics": {
            "model_state": baseline_summary.get("model_state", {}),
            "error_summary": baseline_summary.get("error_summary", {}),
            "class_performance": baseline_summary.get("class_performance", {}),
        },
        "current_metrics": {
            "model_state": current_summary.get("model_state", {}),
            "error_summary": current_summary.get("error_summary", {}),
            "class_performance": current_summary.get("class_performance", {}),
        },
        "deltas": deltas,
        "notes": _build_notes(deltas),
    }


def build_text_summary(
    report: Dict[str, Any], *, baseline_path: Path, current_path: Path
) -> str:
    """Build a short human-readable summary from a trend report payload."""
    lines: List[str] = []
    lines.append("Den10 Trend Summary")
    lines.append(f"timestamp_utc: {report.get('timestamp_utc')}")
    lines.append(f"baseline: {baseline_path}")
    lines.append(f"current: {current_path}")
    lines.append("")

    lines.append("Model deltas")
    for split in SPLITS:
        metric_chunks: List[str] = []
        for metric in METRICS:
            delta_abs = report["deltas"]["model_state"][split][metric]["delta_absolute"]
            delta_pct = report["deltas"]["model_state"][split][metric]["delta_percent"]
            if delta_pct is None:
                metric_chunks.append(f"{metric}={delta_abs:+.6f} (n/a)")
            else:
                metric_chunks.append(f"{metric}={delta_abs:+.6f} ({delta_pct:+.2f}%)")
        lines.append(f"- {split}: " + ", ".join(metric_chunks))

    lines.append("")
    lines.append("Error deltas")
    for key in ERROR_KEYS:
        delta_abs = report["deltas"]["error_summary"][key]["delta_absolute"]
        delta_pct = report["deltas"]["error_summary"][key]["delta_percent"]
        if delta_pct is None:
            lines.append(f"- {key}: {delta_abs:+d} (n/a)")
        else:
            lines.append(f"- {key}: {delta_abs:+d} ({delta_pct:+.2f}%)")

    lines.append("")
    lines.append("Filling class deltas")
    filling = report["deltas"]["class_performance"].get("Filling", {})
    for metric in CLASS_METRICS:
        if metric not in filling:
            continue
        delta_abs = filling[metric]["delta_absolute"]
        delta_pct = filling[metric]["delta_percent"]
        if delta_pct is None:
            lines.append(f"- Filling.{metric}: {delta_abs:+.6f} (n/a)")
        else:
            lines.append(f"- Filling.{metric}: {delta_abs:+.6f} ({delta_pct:+.2f}%)")

    lines.append("")
    lines.append("Notes")
    for note in report.get("notes", []):
        lines.append(f"- {note}")

    return "\n".join(lines)


def compare_summary_files(
    *,
    baseline_path: str | Path,
    current_path: str | Path,
) -> Dict[str, Any]:
    """Read baseline/current summary files and return a trend report payload."""
    baseline_payload = _read_json(Path(baseline_path))
    current_payload = _read_json(Path(current_path))
    return compare_project_summaries(baseline_payload, current_payload)


def save_trend_outputs(
    *,
    report: Dict[str, Any],
    baseline_path: Path,
    current_path: Path,
    json_output_path: str | Path,
    text_output_path: str | Path,
) -> Tuple[Path, Path]:
    """Save JSON trend report and text summary outputs."""
    json_path = Path(json_output_path)
    text_path = Path(text_output_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    text_path.parent.mkdir(parents=True, exist_ok=True)

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    text_summary = build_text_summary(
        report, baseline_path=baseline_path, current_path=current_path
    )
    text_path.write_text(text_summary, encoding="utf-8")
    return json_path, text_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Den10 project summaries against baseline."
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=str(DEFAULT_BASELINE),
        help="Path to baseline project_summary JSON.",
    )
    parser.add_argument(
        "--current",
        type=str,
        required=True,
        help="Path to current project_summary JSON.",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default=str(DEFAULT_JSON_OUTPUT),
        help="Path for generated trend report JSON.",
    )
    parser.add_argument(
        "--out-text",
        type=str,
        default=str(DEFAULT_TEXT_OUTPUT),
        help="Path for generated trend summary text.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline_path = _resolve_default_baseline(Path(args.baseline))
    current_path = Path(args.current)

    report = compare_summary_files(
        baseline_path=baseline_path,
        current_path=current_path,
    )

    json_path, text_path = save_trend_outputs(
        report=report,
        baseline_path=baseline_path,
        current_path=current_path,
        json_output_path=args.out_json,
        text_output_path=args.out_text,
    )

    print(json.dumps(report, indent=2))
    print(f"Saved trend report JSON to: {json_path}")
    print(f"Saved trend summary text to: {text_path}")


if __name__ == "__main__":
    main()
