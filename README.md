# Den10

Den10 is a YOLOv8-based dental detection pipeline with experiment-scoped inference, post-processing, evaluation, and report generation. The active submission flow is:

1. model inference
2. Filling post-processing
3. evaluation
4. reports
5. demo visual outputs

## Current status

- **Option A** is the active data flow: input image -> `run_inference()` raw detections -> `structure_detections()` -> structured output JSON -> visualization image.
- **Current best experiment**: `exp_fix_v1` for overall test precision and mAP.
- `baseline_v1` and `exp_aug_v1` currently evaluate to the same test metrics in the tracked snapshots.
- The main CLI pipeline is experiment-scoped, but the shared reporting helpers still have default `outputs/` fallbacks if they are called without explicit experiment paths. Use the CLI entrypoints below to stay scoped.

## Repository structure

- `src/inference/run_inference.py` - single-image inference and per-image audit/visualization saving.
- `src/inference/batch_inference.py` - folder or single-image batch runner that writes per-image artifacts.
- `src/evaluation/run_evaluation.py` - validation/test evaluation, metric aggregation, and error reports.
- `src/reasoning/structure.py` - class-aware filtering, Filling-specific structuring, and duplicate suppression.
- `src/reporting/audit_report.py` - per-image audit JSON persistence.
- `src/reporting/eval_report.py` - combined and per-split evaluation report persistence.
- `src/utils/experiment_paths.py` - experiment-scoped directories under `experiments/<name>/`.
- `src/utils/debug_filling_filter.py` - debug script that reads the same Filling filter function used by evaluation.
- `experiments/baseline_v1`, `experiments/exp_aug_v1`, `experiments/exp_fix_v1` - frozen experiment snapshots with their own weights, audits, errors, evaluation, and visualizations.
- `data/processed/dataset` - YOLO dataset split into `images/{train,val,test}` and `labels/{train,val,test}`.

## Pipeline

The active pipeline is:

`model.load -> model.predict() -> Filling filter -> class structuring -> evaluation matching -> report saving`

The Filling filter is applied in both inference and evaluation before matching. The same helper function name is used in both places: `_filter_fillings_by_parent_tooth()`.

## How to run

Run all commands from the repository root:

```powershell
cd D:\W\CS_P\Dx32\~Working\~P
```

### Single-image inference

Fresh output: yes. Writes a per-image audit JSON and visualization into the chosen experiment folder.

```powershell
python -m src.inference.run_inference data/processed/dataset/images/test/train_10.png --experiment-name exp_fix_v1
```

### Batch inference

Fresh output: yes. Writes per-image audits and visualizations for every supported image in the folder.

```powershell
python -m src.inference.batch_inference data/processed/dataset/images/test --experiment-name exp_fix_v1
```

### Evaluation

Fresh output: yes. Writes per-split metrics and error reports into the experiment folder. Evaluation reads the model weights from `experiments/<name>/weights/best.pt` and uses existing experiment-scoped artifacts for the report index.

```powershell
python -m src.evaluation.run_evaluation --splits val test --experiment-name exp_fix_v1
```

### Filling debug script

Read-only check: yes. Prints Filling counts before and after the filter for one image. It uses the same filter function as evaluation and loads only the experiment weight file.

```powershell
python src/utils/debug_filling_filter.py
```

## Exact workflow for reproducing results

Recommended order for each experiment snapshot:

1. Confirm `experiments/<name>/weights/best.pt` exists.
2. Run batch inference on the desired image folder to create audits and visualizations.
3. Run evaluation for `val` and `test`.
4. Compare the reports and error summaries.

Example for one experiment:

```powershell
python -m src.inference.batch_inference data/processed/dataset/images/test --experiment-name exp_fix_v1
python -m src.evaluation.run_evaluation --splits val test --experiment-name exp_fix_v1
```

Repeat the same two commands for each snapshot:

```powershell
python -m src.inference.batch_inference data/processed/dataset/images/test --experiment-name baseline_v1
python -m src.evaluation.run_evaluation --splits val test --experiment-name baseline_v1

python -m src.inference.batch_inference data/processed/dataset/images/test --experiment-name exp_aug_v1
python -m src.evaluation.run_evaluation --splits val test --experiment-name exp_aug_v1

python -m src.inference.batch_inference data/processed/dataset/images/test --experiment-name exp_fix_v1
python -m src.evaluation.run_evaluation --splits val test --experiment-name exp_fix_v1
```

## Comparison workflow

Compare these files across `baseline_v1`, `exp_aug_v1`, and `exp_fix_v1`:

- `experiments/<name>/evaluation/evaluation_report.json`
- `experiments/<name>/evaluation/val_evaluation.json`
- `experiments/<name>/evaluation/test_evaluation.json`
- `experiments/<name>/errors/val_error_report.json`
- `experiments/<name>/errors/test_error_report.json`
- `experiments/<name>/audits/*_audit.json`
- `experiments/<name>/visualizations/*_pred.png`

For a quick metric comparison, focus on `test_error_report.json` for TP / FP / FN and `evaluation_report.json` for precision, recall, mAP50, and mAP50-95.

## Demo outputs

Best presentation artifacts live under `experiments/<name>/visualizations/` and `experiments/<name>/audits/`.

Recommended demo set:

- `experiments/baseline_v1/visualizations/*.png` - baseline behavior.
- `experiments/exp_aug_v1/visualizations/*.png` - augmentation snapshot.
- `experiments/exp_fix_v1/visualizations/*.png` - current best experiment.

Use matching image names across experiments for side-by-side comparison. A reliable anchor image already present in the repo is `train_10.png`:

- `experiments/baseline_v1/visualizations/train_10_pred.png`
- `experiments/exp_aug_v1/visualizations/train_10_pred.png`
- `experiments/exp_fix_v1/visualizations/train_10_pred.png`

Useful demo artifacts:

- prediction overlays: `visualizations/*_pred.png`
- audit snapshots: `audits/*_audit.json`
- evaluation summaries: `evaluation/evaluation_report.json`
- Filling before/after checks: `src/utils/debug_filling_filter.py`

## Current experiment snapshot

Latest tracked test-split metrics:

| Experiment | Precision | Recall | mAP50 | mAP50-95 | Filling TP / FP / FN |
| --- | --- | --- | --- | --- | --- |
| `baseline_v1` | 0.8586 | 0.8539 | 0.8758 | 0.5741 | 25 / 36 / 22 |
| `exp_aug_v1` | 0.8586 | 0.8539 | 0.8758 | 0.5741 | 25 / 36 / 22 |
| `exp_fix_v1` | 0.9134 | 0.8621 | 0.9023 | 0.5899 | 19 / 6 / 28 |

`exp_fix_v1` is the current best overall experiment for submission-quality metrics.

## Known issues to be aware of

- The Filling filter is active in both inference and evaluation, but its current implementation still contains a soft fallback for oversized Fillings when confidence is high. It is not a strict hard cutoff.
- `src/reporting/audit_report.py` and `src/reporting/eval_report.py` default to `outputs/` if called without experiment directories. The CLI path passes experiment-scoped directories, so use the CLI commands above.
- `src/evaluation/run_evaluation.py` still contains a legacy `MODEL_PATH` constant that is not used by the active experiment-scoped CLI flow.

## Troubleshooting

- If `best.pt` is missing, verify it exists at `experiments/<name>/weights/best.pt`.
- If imports fail, run commands from the repository root.
- If outputs appear in `outputs/`, you are likely calling a lower-level helper without experiment-scoped directories. Use the CLI entrypoints above instead.
- If evaluation reports do not change after reruns, that is expected when the same weights and deterministic pipeline are used.
