"""Audit the dental AI repository state without changing behavior.

This script generates a structured audit report with sections A-E:
- A. Current state summary
- B. Risk audit
- C. Minimal safe next steps
- D. Refactor recommendations
- E. Safety rules
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List


REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = REPO_ROOT / "outputs"
REPORTS_DIR = OUTPUTS_DIR / "reports"

TARGET_FILES = {
    "inference": REPO_ROOT / "src" / "inference" / "run_inference.py",
    "structure": REPO_ROOT / "src" / "reasoning" / "structure.py",
    "analyze": REPO_ROOT / "src" / "reasoning" / "analyze.py",
    "reporting_dir": REPO_ROOT / "src" / "reporting",
    "config": REPO_ROOT / "configs" / "dental.yaml",
    "converter": REPO_ROOT / "src" / "data" / "coco_yolo.py",
    "weights": REPO_ROOT / "runs" / "detect" / "train" / "weights" / "best.pt",
}


def _exists(path: Path) -> bool:
    return path.exists()


def _read(path: Path) -> str:
    if not path.exists() or not path.is_file():
        return ""
    return path.read_text(encoding="utf-8")


def collect_state() -> Dict[str, object]:
    """Collect file presence and lightweight source signals used by the audit."""
    state: Dict[str, object] = {}

    inf_text = _read(TARGET_FILES["inference"])
    st_text = _read(TARGET_FILES["structure"])
    conv_text = _read(TARGET_FILES["converter"])
    cfg_text = _read(TARGET_FILES["config"])

    reporting_dir = TARGET_FILES["reporting_dir"]
    reporting_entries = []
    if reporting_dir.exists() and reporting_dir.is_dir():
        reporting_entries = sorted(p.name for p in reporting_dir.iterdir())

    state.update(
        {
            "inference_exists": _exists(TARGET_FILES["inference"]),
            "structure_exists": _exists(TARGET_FILES["structure"]),
            "analyze_exists": _exists(TARGET_FILES["analyze"]),
            "reporting_exists": reporting_dir.exists() and reporting_dir.is_dir(),
            "reporting_entries": reporting_entries,
            "config_exists": _exists(TARGET_FILES["config"]),
            "converter_exists": _exists(TARGET_FILES["converter"]),
            "weights_exists": _exists(TARGET_FILES["weights"]),
            "inference_text": inf_text,
            "structure_text": st_text,
            "converter_text": conv_text,
            "config_text": cfg_text,
        }
    )
    return state


def section_a_current_state(state: Dict[str, object]) -> str:
    """Build section A: current state and data flow summary."""
    lines: List[str] = []
    lines.append("A. Current State Summary")
    lines.append("")

    lines.append("Files and responsibilities")
    lines.append(
        "- src/inference/run_inference.py: loads YOLO model, runs single-image inference, "
        "formats raw detections, calls structure_detections, saves annotated image."
    )
    lines.append(
        "- src/reasoning/structure.py: computes bbox centers, separates low-confidence detections, "
        "removes overlaps by IoU, sorts left-to-right, and counts classes."
    )
    lines.append(
        "- src/reasoning/analyze.py: "
        + ("present" if state["analyze_exists"] else "not present")
        + "."
    )
    lines.append(
        "- src/reporting/: "
        + (
            "present with entries: " + ", ".join(state["reporting_entries"])
            if state["reporting_exists"] and state["reporting_entries"]
            else "present but empty."
            if state["reporting_exists"]
            else "not present."
        )
    )
    lines.append(
        "- configs/dental.yaml: dataset training config with class names and train/val/test image paths."
    )
    lines.append(
        "- src/data/coco_yolo.py: converts COCO annotations into YOLO labels and split directories."
    )
    lines.append("")

    lines.append("Data flow (Option A)")
    lines.append(
        "- input image -> run_inference() raw detections -> structure_detections() -> structured output JSON -> visualization image"
    )
    lines.append(
        "- training flow is separate: COCO JSON + raw images -> coco_yolo.py -> data/processed/dataset -> YOLO training artifacts"
    )
    lines.append("")

    lines.append("Single source of truth")
    lines.append(
        "- Raw detection source of truth: detections list created in src/inference/run_inference.py from model boxes."
    )
    lines.append(
        "- Structured output source of truth: dict returned by structure_detections() in src/reasoning/structure.py."
    )

    return "\n".join(lines)


def section_b_risks(state: Dict[str, object]) -> str:
    """Build section B: risk audit with concrete repository-specific findings."""
    inf = str(state["inference_text"])
    st = str(state["structure_text"])

    lines: List[str] = []
    lines.append("B. Risk Audit")
    lines.append("")

    lines.append("Potential information loss")
    if "structured_detection = structure_detections(detections)" in inf:
        lines.append(
            "- Raw detections are computed and then transformed, but only structured output is printed by default; "
            "raw detections are not persisted to outputs/reports."
        )
    else:
        lines.append(
            "- No immediate raw-to-structured handoff risk detected in current inference file."
        )

    lines.append("")
    lines.append("Potential over-filtering")
    if "CONFIDENCE_THRESHOLD = 0.6" in st:
        lines.append(
            "- Confidence cutoff is fixed at 0.6; moderate-confidence true positives may move to low_confidence."
        )
    if 'compute_iou(best["bbox"], det["bbox"])' in st:
        lines.append(
            "- Overlap removal is class-agnostic; overlapping boxes from different classes can suppress each other."
        )

    lines.append("")
    lines.append("Potential missing-teeth inference risk")
    lines.append(
        "- No explicit missing-tooth inference is implemented yet, which is safer than guessing from spacing gaps."
    )
    lines.append(
        "- Future risk: if missing teeth are inferred from x-axis gaps alone, false conclusions are likely."
    )

    lines.append("")
    lines.append("Potential dependency-spaghetti risk")
    if "sys.path.insert(0, str(REPO_ROOT))" in inf:
        lines.append(
            "- Import fallback mutates sys.path at runtime. This solves CLI execution but can hide packaging problems."
        )
    lines.append(
        "- Current dependency graph remains simple (inference -> structure). Risk is low now but can grow once analyze/report modules are added."
    )

    return "\n".join(lines)


def section_c_next_steps() -> str:
    """Build section C: minimal non-destructive next steps."""
    lines = [
        "C. Minimal Safe Next Steps",
        "",
        "1) Add src/reasoning/analyze.py with one pure function analyze_structure(structured) that only flags findings.",
        "2) Add src/reporting/render.py with one function build_report(raw, structured, analysis) returning a serializable dict.",
        "3) In inference main(), keep raw detections in memory and write both raw + structured JSON to outputs/reports/<image>_audit.json.",
        "4) Keep low_confidence detections as a first-class output field in report payloads without dropping them.",
        "5) Add a tiny integration script/test path: image -> detections -> structure -> analysis -> report (no behavior changes to model).",
    ]
    return "\n".join(lines)


def section_d_refactor() -> str:
    """Build section D: function/file boundaries and import hygiene guidance."""
    lines = [
        "D. Refactor Recommendations",
        "",
        "Function boundaries",
        "- Keep run_inference() focused on model IO only.",
        "- Keep structure_detections() pure and deterministic (input dict list -> output dict).",
        "- Add analyze_structure() as pure business-logic function with no file writes.",
        "- Add write_report() as IO-only helper in reporting layer.",
        "",
        "File boundaries",
        "- src/inference/: model loading and prediction entry points.",
        "- src/reasoning/: transformation and rule-based reasoning only.",
        "- src/reporting/: JSON/text rendering and persistence.",
        "- src/utils/: small shared helpers (path helpers, serialization helpers), no business rules.",
        "",
        "Avoid circular imports",
        "- Direction should stay one-way: inference -> reasoning -> reporting.",
        "- Do not import inference modules inside reasoning/reporting.",
        "- If shared constants are needed, place them in src/utils/constants.py and import downward only.",
    ]
    return "\n".join(lines)


def section_e_safety() -> str:
    """Build section E: safety rules for conservative clinical logic."""
    lines = [
        "E. Safety Rules",
        "",
        "- Never delete information unless it is a verified duplicate (for example IoU-based duplicate boxes).",
        "- Never infer missing teeth from spacing gaps alone.",
        "- Never hard-code upper/lower arch separation from a single image.",
        "- If a rule is uncertain, emit a flag with confidence instead of a final decision.",
        "- Preserve both raw detections and low-confidence detections in logs/reports for auditability.",
    ]
    return "\n".join(lines)


def build_audit_report() -> str:
    """Generate the full A-E audit report."""
    state = collect_state()
    sections = [
        section_a_current_state(state),
        section_b_risks(state),
        section_c_next_steps(),
        section_d_refactor(),
        section_e_safety(),
    ]
    return "\n\n".join(sections)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate repository audit report (A-E)."
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save report to outputs/reports/audit_report.txt in addition to printing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_audit_report()
    print(report)

    if args.save:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        report_path = REPORTS_DIR / "audit_report.txt"
        report_path.write_text(report, encoding="utf-8")
        print(f"\nSaved audit report to: {report_path}")


if __name__ == "__main__":
    main()
