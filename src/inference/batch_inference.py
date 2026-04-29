"""Batch runner for the Den10 inference pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List


REPO_ROOT = Path(__file__).resolve().parents[2]

try:
    from src.inference.run_inference import _artifact_name_for_path, process_image
    from src.utils.experiment_paths import resolve_experiment_paths
except ModuleNotFoundError:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from src.inference.run_inference import _artifact_name_for_path, process_image
    from src.utils.experiment_paths import resolve_experiment_paths


SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(root_path: str | Path) -> List[Path]:
    root = Path(root_path)
    if root.is_file():
        return [root]

    return [
        path
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Den10 pipeline over a folder of images and save per-image audit artifacts."
    )
    parser.add_argument("path", help="Path to an image or folder of images")
    parser.add_argument(
        "--experiment-name",
        required=True,
        help="Experiment name (required) that determines experiment output root",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.experiment_name:
        raise ValueError("experiment_name is required")
    paths = resolve_experiment_paths(args.experiment_name)

    target = Path(args.path)

    if not target.exists():
        raise FileNotFoundError(f"Input path not found: {target}")

    image_paths = collect_images(target)
    if not image_paths:
        raise ValueError(f"No supported image files found at: {target}")

    total_reports = 0
    for index, image_path in enumerate(image_paths, start=1):
        artifact_name = _artifact_name_for_path(
            image_path, base_dir=target if target.is_dir() else None
        )
        result = process_image(
            image_path, artifact_name=artifact_name, experiment_paths=paths
        )
        total_reports += 1

        print(json.dumps(result["audit"], indent=2))
        print(f"Saved report to: {result['report_path']}")
        print(f"Saved visualization to: {result['visualization_path']}")
        print(f"Processed {index}/{len(image_paths)}: {image_path}")

    print(f"Completed batch run for {total_reports} image(s).")


if __name__ == "__main__":
    main()
