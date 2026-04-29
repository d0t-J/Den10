"""Ground-truth vs prediction matching helpers for Den10 evaluation."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence, Tuple


def _to_float_list(values: Sequence[Any], expected_len: int) -> List[float]:
    if len(values) != expected_len:
        raise ValueError(f"Expected {expected_len} values, got {len(values)}")
    return [float(v) for v in values]


def _normalize_class_name(class_id: int | None, class_name: Any) -> str:
    if class_name is not None and str(class_name).strip():
        return str(class_name)
    if class_id is None:
        return "unknown"
    return f"class_{class_id}"


def _extract_prediction_items(
    predictions: Iterable[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for pred in predictions:
        bbox = _to_float_list(pred.get("bbox", []), 4)
        class_id = pred.get("class_id")
        class_id = int(class_id) if class_id is not None else None
        class_name = _normalize_class_name(class_id, pred.get("class_name"))

        confidence = pred.get("confidence", 0.0)
        confidence = float(confidence) if confidence is not None else 0.0

        items.append(
            {
                "bbox": bbox,
                "class_id": class_id,
                "class_name": class_name,
                "confidence": confidence,
            }
        )
    return items


def _extract_label_items(labels: Any) -> List[Dict[str, Any]]:
    if isinstance(labels, dict):
        label_items = labels.get("labels")
        if label_items is None:
            label_items = labels.get("annotations")
        if label_items is None:
            label_items = labels.get("items")
        if label_items is None:
            label_items = []

        default_width = labels.get("image_width") or labels.get("width")
        default_height = labels.get("image_height") or labels.get("height")
        image_size = labels.get("image_size")
        if image_size and (default_width is None or default_height is None):
            if isinstance(image_size, Sequence) and len(image_size) >= 2:
                default_width = default_width or image_size[0]
                default_height = default_height or image_size[1]
    else:
        label_items = labels
        default_width = None
        default_height = None

    if label_items is None:
        return []
    if not isinstance(label_items, list):
        raise TypeError(
            "labels must be a list or dict containing a list under labels/annotations/items"
        )

    parsed: List[Dict[str, Any]] = []
    for raw in label_items:
        if isinstance(raw, str):
            parts = raw.strip().split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError(f"Invalid YOLO label line: {raw}")
            class_id = int(float(parts[0]))
            yolo_bbox = [float(v) for v in parts[1:]]
            width = default_width
            height = default_height
            class_name = None
        elif isinstance(raw, dict):
            class_id = raw.get("class_id")
            class_id = int(class_id) if class_id is not None else None
            class_name = raw.get("class_name")

            if "bbox" in raw:
                bbox = _to_float_list(raw["bbox"], 4)
                parsed.append(
                    {
                        "bbox": bbox,
                        "class_id": class_id,
                        "class_name": _normalize_class_name(class_id, class_name),
                    }
                )
                continue

            yolo_bbox = raw.get("yolo_bbox")
            if yolo_bbox is None:
                yolo_bbox = raw.get("yolo")
            if yolo_bbox is None:
                yolo_bbox = raw.get("bbox_yolo")
            if yolo_bbox is None and all(
                key in raw for key in ("x_center", "y_center", "width", "height")
            ):
                yolo_bbox = [
                    raw["x_center"],
                    raw["y_center"],
                    raw["width"],
                    raw["height"],
                ]
            if yolo_bbox is None:
                raise ValueError(
                    "Label dict must contain either bbox (xyxy) or YOLO bbox fields"
                )

            width = raw.get("image_width") or raw.get("width") or default_width
            height = raw.get("image_height") or raw.get("height") or default_height
        else:
            raise TypeError("Each label must be either a YOLO line string or a dict")

        if width is None or height is None:
            raise ValueError(
                "YOLO label conversion requires image width/height in labels payload"
            )

        x_center, y_center, box_width, box_height = _to_float_list(yolo_bbox, 4)
        width = float(width)
        height = float(height)

        x1 = (x_center - box_width / 2.0) * width
        y1 = (y_center - box_height / 2.0) * height
        x2 = (x_center + box_width / 2.0) * width
        y2 = (y_center + box_height / 2.0) * height

        parsed.append(
            {
                "bbox": [x1, y1, x2, y2],
                "class_id": class_id,
                "class_name": _normalize_class_name(class_id, class_name),
            }
        )

    return parsed


def _compute_iou(box1: Sequence[float], box2: Sequence[float]) -> float:
    x_left = max(float(box1[0]), float(box2[0]))
    y_top = max(float(box1[1]), float(box2[1]))
    x_right = min(float(box1[2]), float(box2[2]))
    y_bottom = min(float(box1[3]), float(box2[3]))

    intersection_w = max(0.0, x_right - x_left)
    intersection_h = max(0.0, y_bottom - y_top)
    intersection_area = intersection_w * intersection_h
    if intersection_area <= 0.0:
        return 0.0

    area1 = max(0.0, float(box1[2]) - float(box1[0])) * max(
        0.0, float(box1[3]) - float(box1[1])
    )
    area2 = max(0.0, float(box2[2]) - float(box2[0])) * max(
        0.0, float(box2[3]) - float(box2[1])
    )
    union = area1 + area2 - intersection_area
    if union <= 0.0:
        return 0.0

    return intersection_area / union


def _update_class_counts(
    per_class: Dict[str, Dict[str, int]], class_name: str, field: str
) -> None:
    if class_name not in per_class:
        per_class[class_name] = {"tp": 0, "fp": 0, "fn": 0}
    per_class[class_name][field] += 1


def match_predictions_to_ground_truth(
    predictions: Iterable[Dict[str, Any]],
    labels: Any,
    iou_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Match detections to GT labels using greedy one-to-one IoU assignment.

    Expected prediction item shape uses existing Den10 detections:
    {"class_id": int, "class_name": str, "confidence": float, "bbox": [x1,y1,x2,y2]}

    Labels may be either:
    1) list[dict|str] where dict has bbox (xyxy) or YOLO fields, or str is YOLO line
    2) dict with one of labels/annotations/items + optional image size fields
    """
    if iou_threshold < 0.0 or iou_threshold > 1.0:
        raise ValueError("iou_threshold must be in [0.0, 1.0]")

    pred_items = _extract_prediction_items(predictions)
    gt_items = _extract_label_items(labels)

    per_class: Dict[str, Dict[str, int]] = {}
    for pred in pred_items:
        per_class.setdefault(pred["class_name"], {"tp": 0, "fp": 0, "fn": 0})
    for gt in gt_items:
        per_class.setdefault(gt["class_name"], {"tp": 0, "fp": 0, "fn": 0})

    candidate_pairs: List[Tuple[float, int, int]] = []
    for pred_index, pred in enumerate(pred_items):
        for gt_index, gt in enumerate(gt_items):
            iou = _compute_iou(pred["bbox"], gt["bbox"])
            if iou >= iou_threshold:
                candidate_pairs.append((iou, pred_index, gt_index))

    candidate_pairs.sort(key=lambda item: item[0], reverse=True)

    used_preds: set[int] = set()
    used_gts: set[int] = set()

    matches: List[Dict[str, Any]] = []
    matched_ious: List[float] = []
    matched_confidences: List[float] = []

    tp = 0
    fp = 0
    fn = 0

    for iou, pred_index, gt_index in candidate_pairs:
        if pred_index in used_preds or gt_index in used_gts:
            continue

        used_preds.add(pred_index)
        used_gts.add(gt_index)

        pred = pred_items[pred_index]
        gt = gt_items[gt_index]

        pred_class = pred["class_name"]
        gt_class = gt["class_name"]
        confidence = float(pred["confidence"])

        matches.append(
            {
                "pred_class": pred_class,
                "gt_class": gt_class,
                "iou": float(iou),
                "confidence": confidence,
            }
        )
        matched_ious.append(float(iou))
        matched_confidences.append(confidence)

        if pred_class == gt_class:
            tp += 1
            _update_class_counts(per_class, pred_class, "tp")
        else:
            fp += 1
            fn += 1
            _update_class_counts(per_class, pred_class, "fp")
            _update_class_counts(per_class, gt_class, "fn")

    unmatched_pred_confidences: List[float] = []
    for idx, pred in enumerate(pred_items):
        if idx in used_preds:
            continue
        fp += 1
        pred_class = pred["class_name"]
        _update_class_counts(per_class, pred_class, "fp")
        unmatched_pred_confidences.append(float(pred["confidence"]))

    for idx, gt in enumerate(gt_items):
        if idx in used_gts:
            continue
        fn += 1
        gt_class = gt["class_name"]
        _update_class_counts(per_class, gt_class, "fn")

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "per_class": per_class,
        "matches": matches,
        "matched_ious": matched_ious,
        "matched_confidences": matched_confidences,
        "unmatched_confidences": unmatched_pred_confidences,
    }
