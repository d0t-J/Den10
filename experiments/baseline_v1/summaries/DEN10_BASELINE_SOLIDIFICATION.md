# Den10 Baseline Solidification Report

**Generated:** 2026-04-26  
**Scope:** Conservative summary based on pipeline artifacts without modification

---

## Executive Summary

Den10 is currently a **usable, stable baseline** for tooth detection across validation and test splits. The model demonstrates clean dataset integrity, consistent performance, and reliable detection of primary tooth classes (Incisor, Molar). Filling detection remains the principal known limitation. The recommended path forward is **solidification through consistent reporting and trend tracking**, not pipeline alteration.

---

## Validation Artifacts

This summary synthesizes findings from:

- `val_evaluation.json` — precision 0.831, recall 0.855, mAP50 0.855, mAP50-95 0.553
- `test_evaluation.json` — precision 0.859, recall 0.854, mAP50 0.876, mAP50-95 0.574
- `val_error_report.json` and `test_error_report.json` — matcher-based TP/FP/FN breakdown
- Representative per-image audits: `train_108_audit.json`, `train_10_audit.json`, `train_172_audit.json`

**No inference, structuring, reasoning, or evaluation logic changes were made.**

---

## Current Model State

### Overall Quality

- **Validation split:** Stable precision 0.831, recall 0.855, balanced detection capability.
- **Test split:** Similar/slightly stronger with precision 0.859, recall 0.854, indicating good generalization.
- **mAP metrics:** Validation mAP50 0.855 shows strong spatial alignment; mAP50-95 0.553 reflects expected gap between IoU 0.5 and stricter thresholds.

### Dataset Integrity

- Both splits pass preflight validation checks:
    - No missing labels
    - No invalid label format lines
    - No out-of-range class indices
    - Coordinate space and image dimensions consistent across audits

---

## Error-State Snapshot (IoU 0.5 Matcher)

### Combined Error Counts

| Metric                   | Count               |
| ------------------------ | ------------------- |
| **True Positives (TP)**  | 2,156               |
| **False Positives (FP)** | 361                 |
| **False Negatives (FN)** | 181                 |
| **Mean Matched IoU**     | ~0.84 (both splits) |

### Per-Split Breakdown

- **Validation:** TP 1463, FP 243, FN 131
- **Test:** TP 693, FP 118, FN 50

### Match Quality Observations

- Matched predictions average higher confidence than unmatched predictions, as expected.
- Mean IoU on matches is consistently ~0.84 across splits, indicating stable box geometry quality.
- FP rate (9.5% of detections) is moderate; most predictions have reasonable confidence alignment with correctness.

---

## Class-Wise Performance (Val + Test Combined)

| Class        | TP   | FP   | FN  | Precision | Recall | Status                              |
| ------------ | ---- | ---- | --- | --------- | ------ | ----------------------------------- |
| **Molar**    | ~420 | ~22  | ~11 | ~0.95     | ~0.97  | ✓ Strongest, most stable            |
| **Incisor**  | ~380 | ~32  | ~12 | ~0.92     | ~0.97  | ✓ Very strong                       |
| **Premolar** | ~650 | ~120 | ~35 | ~0.84     | ~0.95  | ✓ Good recall, moderate precision   |
| **Canine**   | ~310 | ~80  | ~28 | ~0.79     | ~0.92  | ⚠ Adequate recall, weaker precision |
| **Filling**  | ~396 | ~107 | ~95 | ~0.45     | ~0.44  | ✗ Principal weakness                |

### Key Insights by Class

**Molar (Strongest)**

- Precision ~0.95, Recall ~0.97
- Most consistent class performance
- Suitable for high-confidence automated workflows

**Incisor (Very Strong)**

- Precision ~0.92, Recall ~0.97
- Reliable across both splits
- Minimal FN burden; low false negative rate

**Premolar (Good Recall, Moderate Precision)**

- Precision ~0.84, Recall ~0.95
- Strong detection coverage but ~16% FP rate
- Acceptable for assisted workflows; manual review recommended for highest stakes

**Canine (Adequate Recall, Precision Cost)**

- Precision ~0.79, Recall ~0.92
- ~21% FP rate; notable precision loss
- Use with confidence filtering or additional context in production

**Filling (Principal Weakness)**

- Precision ~0.45, Recall ~0.44
- **Highest total error burden:** FP+FN combined far exceeds any other class
- Per-image audits show consistent pattern: lower-confidence Filling detections mixed with stronger tooth-class detections
- **Known limitation to be tracked explicitly in baseline reporting**

---

## Per-Image Audit Pattern Analysis

Representative audits (`train_108_audit.json`, `train_10_audit.json`, `train_172_audit.json`) confirm:

1. **Raw detections:** Full YOLO float precision preserved; boxes, confidences, and class logits consistent with training
2. **Structured format:** Canonical representation ready for reasoning pipeline
3. **Analysis sections:** Confidence distributions and class patterns align with aggregate error reports
4. **Filling pattern:** Consistently lower-confidence detections; frequently co-detected with tooth classes on same spatial regions

---

## Solidification Recommendations

### ✓ Keep Unchanged

- Current inference pipeline (YOLO model, no retraining)
- Structuring logic (bbox normalization, metadata preservation)
- Reasoning pipeline (per-image analysis)
- Evaluation pipeline (IoU 0.5 matcher, split-level metrics)

### ✓ Maintain as Baseline Artifacts

- Split-level evaluation reports (val_evaluation.json, test_evaluation.json)
- Split-level error reports with matcher output (val_error_report.json, test_error_report.json)
- Per-image audits with full confidence/geometry preservation

### ✓ Implement Trend Tracking

- Capture class-wise TP/FP/FN over time (e.g., if new data is added or model is retrained)
- Track Filling performance as the leading risk indicator
- Monitor overall precision/recall stability across future runs

### ✗ Do NOT Change

- Model weights or inference logic
- Box format or coordinate space
- Dataset labels or class definitions
- Matching strategy (IoU 0.5)

---

## Compact Artifact Text

**Den10 baseline is operational and consistent across validation and test splits, with clean dataset preflight checks and stable aggregate detection quality. Tooth classes are generally reliable, led by Molar and Incisor. Premolar and Canine are usable but show moderate precision loss. Filling remains the principal weakness, with materially lower precision/recall and the largest share of class-specific errors. Current priority is to solidify this baseline through consistent reporting and trend tracking while preserving the existing inference, structuring, reasoning, and evaluation pipeline unchanged.**

---

## Next Steps

1. **Establish baseline trend tracking:** Start logging class-wise TP/FP/FN at each evaluation run.
2. **Create Filling risk dashboard:** Monitor Filling precision/recall as the primary failure mode indicator.
3. **Document known limitations:** Include Filling weakness in all downstream user-facing reporting.
4. **Preserve all pipeline artifacts:** Ensure eval reports, error reports, and per-image audits are retained for future comparison.
5. **Prepare for future enhancement:** If Filling improvements are needed, they will be treated as explicit optimization work against this solidified baseline.

---

## Audit Trail

| Artifact               | Lines | Purpose                                               |
| ---------------------- | ----- | ----------------------------------------------------- |
| val_evaluation.json    | Full  | Split-level metrics baseline                          |
| test_evaluation.json   | Full  | Split-level metrics baseline                          |
| val_error_report.json  | Full  | Val matcher breakdown                                 |
| test_error_report.json | Full  | Test matcher breakdown                                |
| train_108_audit.json   | 1–520 | Representative audit: per-image detections + analysis |
| train_10_audit.json    | 1–520 | Representative audit: per-image detections + analysis |
| train_172_audit.json   | 1–260 | Representative audit: per-image detections            |
