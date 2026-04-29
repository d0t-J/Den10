"""Convert a COCO dataset into YOLO format.

Input:
- COCO JSON: data/raw/annotations/instances_merged.json
- Images dir: data/raw/images/

Output:
- data/processed/dataset/
  - images/train, val, test
  - labels/train, val, test
"""

from __future__ import annotations

import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
COCO_JSON_PATH = REPO_ROOT / "data" / "raw" / "annotations" / "instances_merged.json"
IMAGES_DIR = REPO_ROOT / "data" / "raw" / "images"
OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "dataset"

SPLITS = {"train": 0.7, "val": 0.2, "test": 0.1}
RANDOM_SEED = 42

# Fixed class mapping required by the task.
CLASS_MAPPING = {
    "Incisor": 0,
    "Canine": 1,
    "Premolar": 2,
    "Molar": 3,
    "Filling": 4,
}


def ensure_output_dirs(base_dir: Path) -> None:
    """Create the expected YOLO directory structure."""
    for split in SPLITS:
        (base_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (base_dir / "labels" / split).mkdir(parents=True, exist_ok=True)


def load_coco(path: Path) -> Dict:
    """Load and parse a COCO JSON file."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_category_id_to_yolo_class(coco: Dict) -> Dict[int, int]:
    """Return category_id -> YOLO class_id for allowed classes only."""
    mapping: Dict[int, int] = {}
    for cat in coco.get("categories", []):
        name = cat.get("name")
        if name in CLASS_MAPPING:
            mapping[int(cat["id"])] = CLASS_MAPPING[name]
    return mapping


def coco_bbox_to_yolo(
    bbox: List[float],
    img_w: float,
    img_h: float,
) -> Tuple[float, float, float, float] | None:
    """Convert COCO bbox [x, y, w, h] to normalized YOLO [x_c, y_c, w, h].

    Coordinates are clipped to image boundaries before normalization.
    Returns None for invalid/empty boxes.
    """
    if img_w <= 0 or img_h <= 0:
        return None

    x, y, w, h = map(float, bbox)
    if w <= 0 or h <= 0:
        return None

    x1 = max(0.0, x)
    y1 = max(0.0, y)
    x2 = min(img_w, x + w)
    y2 = min(img_h, y + h)

    clipped_w = x2 - x1
    clipped_h = y2 - y1
    if clipped_w <= 0 or clipped_h <= 0:
        return None

    x_center = (x1 + x2) / 2.0 / img_w
    y_center = (y1 + y2) / 2.0 / img_h
    norm_w = clipped_w / img_w
    norm_h = clipped_h / img_h

    # Clamp tiny floating errors to [0, 1].
    x_center = min(1.0, max(0.0, x_center))
    y_center = min(1.0, max(0.0, y_center))
    norm_w = min(1.0, max(0.0, norm_w))
    norm_h = min(1.0, max(0.0, norm_h))

    return x_center, y_center, norm_w, norm_h


def collect_yolo_annotations(
    coco: Dict,
    category_map: Dict[int, int],
) -> Tuple[Dict[int, List[str]], Counter]:
    """Build image_id -> YOLO label lines and per-class distribution."""
    labels_by_image: Dict[int, List[str]] = defaultdict(list)
    class_distribution: Counter = Counter()

    image_info = {int(img["id"]): img for img in coco.get("images", [])}

    for ann in coco.get("annotations", []):
        cat_id = int(ann.get("category_id", -1))
        if cat_id not in category_map:
            continue

        img_id = int(ann.get("image_id", -1))
        img = image_info.get(img_id)
        if not img:
            continue

        converted = coco_bbox_to_yolo(
            bbox=ann.get("bbox", []),
            img_w=float(img.get("width", 0)),
            img_h=float(img.get("height", 0)),
        )
        if converted is None:
            continue

        cls_id = category_map[cat_id]
        x_c, y_c, w, h = converted
        line = f"{cls_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}"
        labels_by_image[img_id].append(line)
        class_distribution[cls_id] += 1

    return labels_by_image, class_distribution


def split_items(items: List[Dict], seed: int) -> Dict[str, List[Dict]]:
    """Split items into train/val/test using 70/20/10 and deterministic seed."""
    rng = random.Random(seed)
    shuffled = items[:]
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * SPLITS["train"])
    n_val = int(n * SPLITS["val"])
    n_test = n - n_train - n_val

    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val : n_train + n_val + n_test],
    }


def write_yolo_dataset(
    split_images: Dict[str, List[Dict]],
    labels_by_image: Dict[int, List[str]],
    source_images_dir: Path,
    output_dir: Path,
) -> None:
    """Copy images and write YOLO label files for each split."""
    for split, images in split_images.items():
        for img in images:
            image_id = int(img["id"])
            image_name = str(img["file_name"])

            src_img = source_images_dir / image_name
            if not src_img.exists():
                # Skip if file is missing on disk.
                continue

            dst_img = output_dir / "images" / split / Path(image_name).name
            dst_lbl = output_dir / "labels" / split / f"{Path(image_name).stem}.txt"

            shutil.copy2(src_img, dst_img)

            with dst_lbl.open("w", encoding="utf-8") as f:
                f.write("\n".join(labels_by_image.get(image_id, [])))
                f.write("\n")


def validate_output(output_dir: Path) -> None:
    """Validate label values and image-label pairing constraints."""
    errors: List[str] = []

    for split in SPLITS:
        image_dir = output_dir / "images" / split
        label_dir = output_dir / "labels" / split

        image_stems = {p.stem for p in image_dir.iterdir() if p.is_file()}
        label_stems = {p.stem for p in label_dir.iterdir() if p.is_file()}

        # Every output image must have a corresponding label file.
        missing_labels = sorted(image_stems - label_stems)
        if missing_labels:
            errors.append(
                f"[{split}] Missing label files for images: {missing_labels[:5]}"
            )

        for label_file in label_dir.glob("*.txt"):
            lines = [
                ln.strip() for ln in label_file.read_text(encoding="utf-8").splitlines()
            ]
            lines = [ln for ln in lines if ln]
            if not lines:
                errors.append(f"[{split}] Empty label file: {label_file.name}")
                continue

            for line_no, line in enumerate(lines, start=1):
                parts = line.split()
                if len(parts) != 5:
                    errors.append(
                        f"[{split}] Invalid label format in {label_file.name}:{line_no}"
                    )
                    continue
                try:
                    values = [float(v) for v in parts[1:]]
                except ValueError:
                    errors.append(
                        f"[{split}] Non-numeric values in {label_file.name}:{line_no}"
                    )
                    continue

                if any(v < 0.0 or v > 1.0 for v in values):
                    errors.append(
                        f"[{split}] Out-of-range value in {label_file.name}:{line_no}"
                    )

    if errors:
        print("Validation failed:")
        for err in errors:
            print(f"- {err}")
        raise ValueError(f"Validation errors found: {len(errors)}")


def main() -> None:
    ensure_output_dirs(OUTPUT_DIR)

    coco = load_coco(COCO_JSON_PATH)
    category_map = build_category_id_to_yolo_class(coco)

    labels_by_image, class_distribution = collect_yolo_annotations(coco, category_map)

    # Keep only images that have at least one valid annotation.
    all_images = coco.get("images", [])
    eligible_images = [img for img in all_images if int(img["id"]) in labels_by_image]

    split_images = split_items(eligible_images, RANDOM_SEED)

    write_yolo_dataset(
        split_images=split_images,
        labels_by_image=labels_by_image,
        source_images_dir=IMAGES_DIR,
        output_dir=OUTPUT_DIR,
    )

    validate_output(OUTPUT_DIR)

    # Summary report.
    print("COCO -> YOLO conversion completed.")
    print(f"Total images in COCO: {len(all_images)}")
    print(f"Total images with annotations (used): {len(eligible_images)}")
    print("Split counts:")
    for split in ("train", "val", "test"):
        print(f"  {split}: {len(split_images[split])}")

    print("Class distribution:")
    inv_class = {v: k for k, v in CLASS_MAPPING.items()}
    for class_id in sorted(inv_class):
        print(
            f"  {inv_class[class_id]} ({class_id}): {class_distribution.get(class_id, 0)}"
        )


if __name__ == "__main__":
    main()
