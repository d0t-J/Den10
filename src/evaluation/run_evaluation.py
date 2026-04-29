"""Formal validation/test evaluation for the Den10 YOLO model."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List

from PIL import Image
import yaml
from ultralytics import YOLO  # type: ignore


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_CONFIG_PATH = REPO_ROOT / "configs" / "dental.yaml"
MODEL_PATH = REPO_ROOT / "runs" / "detect" / "train" / "weights" / "best.pt"
SUPPORTED_SPLITS = ("val", "test")
SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
REPORTS_DIR = REPO_ROOT / "outputs" / "reports"
VISUALIZATIONS_DIR = REPO_ROOT / "outputs" / "visualizations"
EVALUATION_REPORTS_DIR = REPORTS_DIR / "evaluation"
AUDIT_REPORTS_DIR = REPORTS_DIR / "audits"

try:
    from src.inference.run_inference import load_model
    from src.evaluation.match import match_predictions_to_ground_truth
    from src.reasoning.structure import (
        CLASS_CONFIDENCE_THRESHOLDS,
        filter_low_confidence_by_class,
    )
    from src.reporting.eval_report import (
        build_evaluation_payload,
        save_evaluation_report,
        save_split_evaluation_report,
    )
except ModuleNotFoundError:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from src.inference.run_inference import load_model
    from src.evaluation.match import match_predictions_to_ground_truth
    from src.reasoning.structure import (
        CLASS_CONFIDENCE_THRESHOLDS,
        filter_low_confidence_by_class,
    )
    from src.reporting.eval_report import (
        build_evaluation_payload,
        save_evaluation_report,
        save_split_evaluation_report,
    )
from src.utils.experiment_paths import resolve_experiment_paths


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML structure in {path}")
    return data


def _resolve_dataset_root(data_config: Dict[str, Any], config_path: Path) -> Path:
    dataset_root = data_config.get("path")
    if dataset_root is None:
        raise ValueError(f"Missing 'path' entry in {config_path}")
    root_path = Path(dataset_root)
    if not root_path.is_absolute():
        root_path = (REPO_ROOT / root_path).resolve()
    return root_path


def _collect_files(root: Path, suffixes: Iterable[str]) -> List[Path]:
    if not root.exists():
        return []
    return [
        path
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix.lower() in suffixes
    ]


def _read_label_file(label_path: Path) -> Dict[str, Any]:
    lines = [
        line.strip() for line in label_path.read_text(encoding="utf-8").splitlines()
    ]
    lines = [line for line in lines if line]

    invalid_lines: List[str] = []
    class_ids: List[int] = []
    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            invalid_lines.append(line)
            continue
        try:
            class_id = int(float(parts[0]))
            values = [float(value) for value in parts[1:]]
        except ValueError:
            invalid_lines.append(line)
            continue
        if any(value < 0.0 or value > 1.0 for value in values):
            invalid_lines.append(line)
            continue
        class_ids.append(class_id)

    return {
        "line_count": len(lines),
        "class_ids": class_ids,
        "invalid_lines": invalid_lines,
    }


def _preflight_split(
    dataset_root: Path, split_name: str, num_classes: int
) -> Dict[str, Any]:
    image_dir = dataset_root / "images" / split_name
    label_dir = dataset_root / "labels" / split_name

    images = _collect_files(image_dir, SUPPORTED_IMAGE_SUFFIXES)
    labels = _collect_files(label_dir, {".txt"})

    image_stems = {path.stem for path in images}
    label_stems = {path.stem for path in labels}

    missing_labels = sorted(image_stems - label_stems)
    missing_images = sorted(label_stems - image_stems)

    empty_labels: List[str] = []
    invalid_labels: Dict[str, List[str]] = {}
    out_of_range_classes: Dict[str, List[int]] = {}
    label_class_counts: Dict[int, int] = {}

    for label_path in labels:
        info = _read_label_file(label_path)
        if info["line_count"] == 0:
            empty_labels.append(label_path.name)
        if info["invalid_lines"]:
            invalid_labels[label_path.name] = info["invalid_lines"]

        for class_id in info["class_ids"]:
            label_class_counts[class_id] = label_class_counts.get(class_id, 0) + 1
            if class_id < 0 or class_id >= num_classes:
                out_of_range_classes.setdefault(label_path.name, []).append(class_id)

    issues: List[str] = []
    if missing_labels:
        issues.append(f"missing_label_files={len(missing_labels)}")
    if missing_images:
        issues.append(f"orphan_label_files={len(missing_images)}")
    if invalid_labels:
        issues.append(f"invalid_label_lines={len(invalid_labels)}")
    if out_of_range_classes:
        issues.append(f"out_of_range_classes={len(out_of_range_classes)}")

    return {
        "image_dir": str(image_dir),
        "label_dir": str(label_dir),
        "images": len(images),
        "labels": len(labels),
        "missing_label_files": missing_labels,
        "orphan_label_files": missing_images,
        "empty_label_files": empty_labels,
        "invalid_label_lines": invalid_labels,
        "out_of_range_classes": out_of_range_classes,
        "label_class_distribution": {
            str(k): v for k, v in sorted(label_class_counts.items())
        },
        "issues": issues,
        "ready": not issues,
    }


def _metrics_to_dict(results: Any) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}

    results_dict = getattr(results, "results_dict", None)
    if isinstance(results_dict, dict):
        metrics.update(results_dict)

    box = getattr(results, "box", None)
    if box is not None:
        for key, attr in (
            ("precision", "mp"),
            ("recall", "mr"),
            ("map50", "map50"),
            ("map50_95", "map"),
        ):
            if key not in metrics and hasattr(box, attr):
                metrics[key] = float(getattr(box, attr))

    for key in list(metrics.keys()):
        value = metrics[key]
        if hasattr(value, "item"):
            metrics[key] = float(value.item())
        elif isinstance(value, (int, float)):
            metrics[key] = float(value)

    return metrics


def _normalize_class_names(names: Any) -> Dict[int, str]:
    if isinstance(names, dict):
        normalized: Dict[int, str] = {}
        for key, value in names.items():
            normalized[int(key)] = str(value)
        return normalized
    if isinstance(names, list):
        return {idx: str(value) for idx, value in enumerate(names)}
    raise ValueError("Unsupported class names format in data config")


def _predict_image_detections(
    model: YOLO, image_path: Path, class_names: Dict[int, str]
) -> List[Dict[str, Any]]:
    results = model.predict(source=str(image_path), verbose=False)
    if not results:
        return []

    detections: List[Dict[str, Any]] = []
    boxes = getattr(results[0], "boxes", None)
    if boxes is None:
        return detections

    for box in boxes:
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        detections.append(
            {
                "class_id": class_id,
                "class_name": class_names.get(class_id, f"class_{class_id}"),
                "confidence": confidence,
                "bbox": [x1, y1, x2, y2],
            }
        )

    # First, apply lightweight Filling spatial + confidence rule before
    # delegating to the standard class-threshold filtering.
    detections = _filter_fillings_by_parent_tooth(detections, filling_conf=0.30)

    kept_detections, _ = filter_low_confidence_by_class(
        detections,
        class_thresholds=CLASS_CONFIDENCE_THRESHOLDS,
    )

    return kept_detections


def _filter_fillings_by_parent_tooth(
    detections: List[Dict[str, Any]], filling_conf: float = 0.30
) -> List[Dict[str, Any]]:
    """Lightweight spatial + confidence filter for Filling detections.

    Keep a Filling only if confidence >= filling_conf, its bbox center lies
    inside a tooth bbox (classes 0-3), and Filling/Tooth area ratio <= 0.20.
    This is intentionally simple and fast (no geometry libraries).
    """
    max_area_ratio = 0.20
    tooth_ids = {0, 1, 2, 3}
    tooth_boxes: List[List[float]] = []
    for d in detections:
        cid = d.get("class_id")
        if cid in tooth_ids:
            tooth_boxes.append([float(v) for v in d["bbox"]])

    if not tooth_boxes:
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


def _load_labels_for_image(
    label_path: Path, image_path: Path, class_names: Dict[int, str]
) -> Dict[str, Any]:
    with Image.open(image_path) as image:
        image_width, image_height = image.size

    if not label_path.exists():
        return {
            "labels": [],
            "invalid_lines": [],
            "image_width": image_width,
            "image_height": image_height,
        }

    lines = [
        line.strip() for line in label_path.read_text(encoding="utf-8").splitlines()
    ]
    lines = [line for line in lines if line]

    label_items: List[Dict[str, Any]] = []
    invalid_lines: List[str] = []

    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            invalid_lines.append(line)
            continue

        try:
            class_id = int(float(parts[0]))
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])
        except ValueError:
            invalid_lines.append(line)
            continue

        if any(
            value < 0.0 or value > 1.0 for value in (x_center, y_center, width, height)
        ):
            invalid_lines.append(line)
            continue

        label_items.append(
            {
                "class_id": class_id,
                "class_name": class_names.get(class_id, f"class_{class_id}"),
                "yolo_bbox": [x_center, y_center, width, height],
            }
        )

    return {
        "labels": label_items,
        "invalid_lines": invalid_lines,
        "image_width": image_width,
        "image_height": image_height,
    }


def _summarize_float_values(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None}
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
    }


def _save_split_error_report(
    split_name: str, payload: Dict[str, Any], errors_dir: Path | None = None
) -> Path:
    target_dir = Path(errors_dir) if errors_dir is not None else EVALUATION_REPORTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    report_path = target_dir / f"{split_name}_error_report.json"
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return report_path


def _evaluate_detection_errors(
    model: YOLO,
    split_name: str,
    dataset_root: Path,
    image_paths: List[Path],
    class_names: Dict[int, str],
    iou_threshold: float = 0.5,
) -> Dict[str, Any]:
    label_dir = dataset_root / "labels" / split_name

    total_tp = 0
    total_fp = 0
    total_fn = 0

    per_class: Dict[str, Dict[str, int]] = {}
    confusion_matrix: Dict[str, Dict[str, int]] = defaultdict(dict)

    matched_ious: List[float] = []
    matched_confidences: List[float] = []
    unmatched_confidences: List[float] = []

    images_evaluated = 0
    images_with_invalid_labels: List[Dict[str, Any]] = []

    for image_path in image_paths:
        label_path = label_dir / f"{image_path.stem}.txt"
        label_payload = _load_labels_for_image(label_path, image_path, class_names)

        if label_payload["invalid_lines"]:
            images_with_invalid_labels.append(
                {
                    "image": image_path.name,
                    "label_path": str(label_path),
                    "invalid_lines": label_payload["invalid_lines"],
                }
            )

        predictions = _predict_image_detections(model, image_path, class_names)
        match_result = match_predictions_to_ground_truth(
            predictions=predictions,
            labels={
                "labels": label_payload["labels"],
                "image_width": label_payload["image_width"],
                "image_height": label_payload["image_height"],
            },
            iou_threshold=iou_threshold,
        )

        images_evaluated += 1
        total_tp += int(match_result["tp"])
        total_fp += int(match_result["fp"])
        total_fn += int(match_result["fn"])

        for class_name, counts in match_result["per_class"].items():
            class_bucket = per_class.setdefault(class_name, {"tp": 0, "fp": 0, "fn": 0})
            class_bucket["tp"] += int(counts.get("tp", 0))
            class_bucket["fp"] += int(counts.get("fp", 0))
            class_bucket["fn"] += int(counts.get("fn", 0))

        for match in match_result["matches"]:
            gt_class = str(match["gt_class"])
            pred_class = str(match["pred_class"])
            confusion_matrix[gt_class][pred_class] = (
                int(confusion_matrix[gt_class].get(pred_class, 0)) + 1
            )

        matched_ious.extend(float(v) for v in match_result.get("matched_ious", []))
        matched_confidences.extend(
            float(v) for v in match_result.get("matched_confidences", [])
        )
        unmatched_confidences.extend(
            float(v) for v in match_result.get("unmatched_confidences", [])
        )

    return {
        "split": split_name,
        "iou_threshold": float(iou_threshold),
        "images_evaluated": images_evaluated,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "per_class": per_class,
        "class_confusion": {k: dict(v) for k, v in confusion_matrix.items()},
        "matched_iou_stats": _summarize_float_values(matched_ious),
        "matched_confidence_stats": _summarize_float_values(matched_confidences),
        "unmatched_confidence_stats": _summarize_float_values(unmatched_confidences),
        "images_with_invalid_labels": images_with_invalid_labels,
    }


def _find_existing_audit_json(
    image_path: Path, split_name: str, audits_dir: Path | None = None
) -> str | None:
    base_audits = Path(audits_dir) if audits_dir is not None else AUDIT_REPORTS_DIR
    candidates = [
        base_audits / f"{image_path.stem}_audit.json",
        REPORTS_DIR / f"{image_path.stem}_audit.json",
        REPORTS_DIR / split_name / f"{image_path.stem}_audit.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


def _find_existing_visualization(
    image_path: Path, split_name: str, visualizations_dir: Path | None = None
) -> str | None:
    base_vis = (
        Path(visualizations_dir)
        if visualizations_dir is not None
        else VISUALIZATIONS_DIR
    )
    candidates = [
        base_vis / f"{image_path.stem}_pred{image_path.suffix}",
        base_vis / split_name / f"{image_path.stem}_pred{image_path.suffix}",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


def _build_artifact_index(
    split_name: str, images: List[Path], experiment_paths: dict
) -> List[Dict[str, Any]]:
    artifact_index: List[Dict[str, Any]] = []
    audits_dir = (
        Path(experiment_paths.get("audits_dir"))
        if experiment_paths.get("audits_dir")
        else None
    )
    vis_dir = (
        Path(experiment_paths.get("visualizations_dir"))
        if experiment_paths.get("visualizations_dir")
        else None
    )

    for image_path in images:
        artifact_index.append(
            {
                "image_path": str(image_path),
                "audit_json": _find_existing_audit_json(
                    image_path, split_name, audits_dir=audits_dir
                ),
                "visualization": _find_existing_visualization(
                    image_path, split_name, visualizations_dir=vis_dir
                ),
            }
        )
    return artifact_index


def evaluate_split(
    model: YOLO,
    split_name: str,
    dataset_root: Path,
    num_classes: int,
    class_names: Dict[int, str],
    *,
    experiment_paths: dict,
) -> Dict[str, Any]:
    preflight = _preflight_split(dataset_root, split_name, num_classes)
    timestamp_utc = datetime.now(timezone.utc).isoformat()
    image_paths = _collect_files(
        dataset_root / "images" / split_name, SUPPORTED_IMAGE_SUFFIXES
    )

    split_payload: Dict[str, Any] = {
        "split": split_name,
        "timestamp_utc": timestamp_utc,
        "preflight": preflight,
        "status": "skipped" if not preflight["ready"] else "pending",
        "metrics": {},
        "report_path": None,
        "total_images": len(image_paths),
        "processed_images": 0,
        "skipped_images": len(image_paths),
        "artifact_index": _build_artifact_index(
            split_name, image_paths, experiment_paths=experiment_paths
        ),
        "error_report_path": None,
        "error_summary": {},
    }

    if not preflight["ready"]:
        split_payload["status"] = "failed_preflight"
        split_payload["error"] = "Dataset integrity checks failed."
        return split_payload

    ul_project = str(Path(experiment_paths.get("evaluation_dir")) / "ultralytics")

    results = model.val(
        data=str(DATA_CONFIG_PATH),
        split=split_name,
        project=ul_project,
        name=split_name,
        exist_ok=True,
        save=False,
        plots=False,
        save_json=False,
        verbose=False,
    )

    split_payload["metrics"] = _metrics_to_dict(results)

    error_summary = _evaluate_detection_errors(
        model=model,
        split_name=split_name,
        dataset_root=dataset_root,
        image_paths=image_paths,
        class_names=class_names,
        iou_threshold=0.5,
    )
    weights_dir = experiment_paths.get("weights_dir")
    if weights_dir is None:
        raise ValueError("experiment_paths must include weights_dir")
    error_payload = {
        "schema_version": "den10.eval.errors.v1",
        "timestamp_utc": timestamp_utc,
        "model_path": str(Path(weights_dir) / "best.pt"),
        "data_config_path": str(DATA_CONFIG_PATH),
        **error_summary,
    }
    error_report_path = _save_split_error_report(
        split_name, error_payload, errors_dir=experiment_paths.get("errors_dir")
    )

    split_payload["status"] = "ok"
    split_payload["processed_images"] = len(image_paths)
    split_payload["skipped_images"] = 0
    split_payload["error_report_path"] = str(error_report_path)
    split_payload["error_summary"] = {
        "tp": error_summary["tp"],
        "fp": error_summary["fp"],
        "fn": error_summary["fn"],
        "images_evaluated": error_summary["images_evaluated"],
    }
    return split_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run formal evaluation on the Den10 val/test splits."
    )
    parser.add_argument(
        "--splits",
        nargs="*",
        default=list(SUPPORTED_SPLITS),
        choices=list(SUPPORTED_SPLITS),
        help="Which dataset splits to evaluate.",
    )
    parser.add_argument(
        "--experiment-name",
        required=True,
        help="Experiment name (required) that determines experiment output root",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not DATA_CONFIG_PATH.exists():
        raise FileNotFoundError(f"Dataset config not found: {DATA_CONFIG_PATH}")

    data_config = _load_yaml(DATA_CONFIG_PATH)
    dataset_root = _resolve_dataset_root(data_config, DATA_CONFIG_PATH)
    class_names = _normalize_class_names(data_config.get("names", {}))
    num_classes = len(class_names)
    if num_classes <= 0:
        raise ValueError(f"No class names found in {DATA_CONFIG_PATH}")

    split_reports: Dict[str, Dict[str, Any]] = {}
    if not args.experiment_name:
        raise ValueError("experiment_name is required")
    paths = resolve_experiment_paths(args.experiment_name)

    # strict model path resolution for active runs
    model_weights = Path(paths.get("weights_dir")) / "best.pt"
    if not model_weights.exists():
        raise FileNotFoundError(f"Model weights not found at: {model_weights}")
    model = load_model(model_path=model_weights)

    for split_name in args.splits:
        split_report = evaluate_split(
            model,
            split_name,
            dataset_root,
            num_classes,
            class_names,
            experiment_paths=paths,
        )
        split_reports[split_name] = split_report
        split_path = save_split_evaluation_report(
            payload=split_report,
            split_name=split_name,
            evaluation_dir=paths.get("evaluation_dir"),
        )
        split_report["report_path"] = str(split_path)

    combined_payload = build_evaluation_payload(
        model_path=str(model_weights),
        data_config_path=DATA_CONFIG_PATH,
        split_reports=split_reports,
    )
    combined_report_path = save_evaluation_report(
        payload=combined_payload, evaluation_dir=paths.get("evaluation_dir")
    )

    print(json.dumps(combined_payload, indent=2))
    print(f"Saved combined evaluation report to: {combined_report_path}")
    for split_name, split_report in split_reports.items():
        print(f"{split_name}: {split_report.get('report_path')}")


if __name__ == "__main__":
    main()
