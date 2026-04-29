from __future__ import annotations

from pathlib import Path
from typing import Dict


REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_experiment_paths(
    experiment_name: str, repo_root: Path | None = None
) -> Dict[str, Path]:
    """Return canonical experiment-scoped paths and ensure directories exist.

    Paths returned:
      - experiment_root
      - weights_dir
      - training_dir
      - evaluation_dir
      - errors_dir
      - trends_dir
      - summaries_dir
      - audits_dir
      - visualizations_dir

    This helper creates all directories (parents=True, exist_ok=True).
    """
    if repo_root is None:
        repo_root = REPO_ROOT

    if not experiment_name:
        raise ValueError("experiment_name must be a non-empty string")

    experiment_root = (Path(repo_root) / "experiments" / experiment_name).resolve()

    weights_dir = experiment_root / "weights"
    training_dir = experiment_root / "training"
    evaluation_dir = experiment_root / "evaluation"
    errors_dir = experiment_root / "errors"
    trends_dir = experiment_root / "trends"
    summaries_dir = experiment_root / "summaries"
    audits_dir = experiment_root / "audits"
    visualizations_dir = experiment_root / "visualizations"

    # create directories
    for p in (
        weights_dir,
        training_dir,
        evaluation_dir,
        errors_dir,
        trends_dir,
        summaries_dir,
        audits_dir,
        visualizations_dir,
    ):
        p.mkdir(parents=True, exist_ok=True)

    return {
        "experiment_root": experiment_root,
        "weights_dir": weights_dir,
        "training_dir": training_dir,
        "evaluation_dir": evaluation_dir,
        "errors_dir": errors_dir,
        "trends_dir": trends_dir,
        "summaries_dir": summaries_dir,
        "audits_dir": audits_dir,
        "visualizations_dir": visualizations_dir,
    }
