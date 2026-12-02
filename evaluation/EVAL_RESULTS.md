# Drishti — Evaluation Results

*(Phase 7 evaluation report. Results below distinguish measured benchmark outputs from provisional processing and tests that have not been performed.)*

---

## 1. Detection accuracy

**How this was produced:**
```
python evaluation/eval_detection.py
```

### 1a. COCO128 (standardised benchmark subset)

| Metric | Value |
|---|---:|
| Images evaluated | 128 |
| Ground-truth instances | 929 |
| mAP@0.5 | 0.605 |
| mAP@0.5:0.95 | 0.445 |
| Mean precision | 0.639 |
| Mean recall | 0.536 |

Per-class (relevant classes only):

| Class | AP@0.5 | Precision | Recall |
|---|---:|---:|---:|
| person | 0.761 | 0.793 | 0.677 |
| bicycle | 0.314 | 0.514 | 0.333 |
| car | 0.265 | 0.813 | 0.217 |
| motorcycle | 0.898 | 0.687 | 0.887 |
| bus | 0.724 | 0.491 | 0.714 |
| truck | 0.469 | 1.000 | 0.332 |
| traffic light | 0.198 | 0.734 | 0.200 |
| stop sign | 0.995 | 1.000 | 0.992 |
| bench | 0.619 | 0.839 | 0.582 |
| chair | 0.442 | 0.506 | 0.514 |
| dog | 0.785 | 0.603 | 0.889 |
| backpack | 0.375 | 0.589 | 0.333 |
| suitcase | 0.745 | 0.635 | 0.883 |

All 13 reported relevant classes were present in the evaluated subset. No absent-class values are being represented as zero.

### 1b. Custom real-world validation (manually annotated subset)

**Evaluation command:** custom validation against `evaluation/custom_dataset/validation/data.yaml`, using the 30-image validation subset.

| Dataset detail | Value |
|---|---:|
| Phone images collected in the full dataset | 120 |
| Validation images evaluated | 30 |
| Manually annotated ground-truth boxes | 181 |
| Annotation files matched to images | 30 / 30 |
| Empty-background images | 3 |
| Invalid YOLO annotation rows | 0 |

The user confirmed that the validation subset annotations in `validation/labels_draft/` were manually created, and that the three empty annotation files correspond to images containing none of the target objects. The evaluation used copies of these annotation files in `validation/labels/`; the original draft files were preserved.

**Overall metrics:**

| Metric | Value |
|---|---:|
| mAP@0.5 | 0.883 |
| mAP@0.5:0.95 | 0.818 |
| Mean precision (classes with ground-truth instances) | 0.731 |
| Mean recall (classes with ground-truth instances) | 0.914 |
| Preprocess speed | 1.8 ms/image |
| Inference speed | 55.2 ms/image |
| Postprocess speed | 1.7 ms/image |

**Per-class results:**

| Class | AP@0.5 | Precision | Recall |
|---|---:|---:|---:|
| person | 0.989 | 0.855 | 1.000 |
| bicycle | 0.497 | 0.346 | 1.000 |
| car | 0.975 | 0.815 | 1.000 |
| motorcycle | 0.948 | 0.690 | 0.973 |
| truck | 0.989 | 0.755 | 1.000 |
| traffic light | 0.787 | 0.653 | 0.479 |
| dog | 0.995 | 1.000 | 0.949 |

The following relevant classes had zero ground-truth instances in this 30-image subset and therefore have no per-class metric in this run: backpack, bench, bus, chair, stop sign, suitcase.

**Interpretation and limitations:** Results are strong on this small, user-photographed validation subset, but 30 images are not sufficient to establish performance across all environments or conditions. Bicycle AP (0.497) and traffic-light recall (0.479) are the weakest reported class metrics and merit further testing. These metrics describe the evaluated YOLOv8n model on this specific manually annotated subset; they should not be generalized beyond its coverage.

---

## 2. Depth accuracy

**Evaluation script:**
```
python evaluation/eval_depth.py
```

### Qualitative processing results

- Images processed: 112
- Bounding boxes processed: 718
- Minimum predicted distance: 0.28 m
- Median predicted distance: 3.05 m
- Maximum predicted distance: 15.0 m (configured output cap)
- Predictions within the configured 0.01–15.0 m range: 718 / 718
- Depth inference was performed once per image; the resulting depth map was reused for its bounding boxes.
- Qualitative predictions were saved locally to `evaluation/depth_predictions_qualitative.csv`.

### Ground-truth accuracy

- Tape-measured test points available: 0
- MAE (Mean Absolute Error): Not available
- MAPE (Mean Absolute Percentage Error): Not available

The tape-measure log (`evaluation/depth_test_log.csv`) contains only its column header and no measured data rows. Consequently, MAE and MAPE cannot be calculated. The 718 predictions above describe model output only; they are not independent accuracy measurements.

The depth evaluation points should be different objects from the Phase 2 calibration points (chair/desk/bed/shelf). Testing on the calibration objects again would not provide an independent accuracy check.

*No predicted-versus-real plot is committed because there are no tape-measured test points to plot.*

**Known limitation:** the relative-depth-to-metres conversion uses a provisional global linear calibration. Without independent tape-measured test points, its real-world distance error has not been quantified.

---

## 3. Latency

**How this was produced:**
```
python evaluation/eval_latency.py
```

- Number of frames: 30
- Test source: local CPU benchmark using images from `test_data/`
- Measurement scope: local pipeline stages; network transport and phone-camera capture are not included.

| Stage | Mean (ms) | Median (ms) | p95 (ms) |
|---|---:|---:|---:|
| Detection (YOLOv8n) | 52.1 | 47.2 | 72.1 |
| Depth (Depth Anything V2 / MiDaS) | 850.3 | 835.9 | 970.0 |
| Fusion (scoring + debounce) | 0.7 | 0.8 | 1.1 |
| **Total** | **903.2** | **883.6** | **1021.9** |

*The latency chart is generated locally by the evaluation script and is not currently tracked in the repository.*

**Context:** Phase 6's phone/WiFi demonstration via Cloudflare tunnel was previously reported at approximately 450 ms end-to-end (other test observations were higher). The Phase 7 local CPU benchmark measured 903.2 ms mean pipeline latency over 30 frames. These figures have different measurement boundaries and conditions, so they should not be compared as equivalent measurements.

---

## 4. Real-world usability test (qualitative)

**Status: Not performed.**

No volunteer obstacle-course runs, success-rate observations, near-miss records, subjective feedback, or usability recording have been collected. No usability or safe-navigation claim is made from this section.

- Course setup: Not performed
- Number of runs: 0
- Success rate: Not measured
- Near-misses: Not recorded
- Volunteer feedback: Not collected
- Video/recording: Not available

---

## 5. Summary

Phase 7 has produced a COCO128 detection benchmark (mAP@0.5 0.605; mAP@0.5:0.95 0.445), a manually annotated 30-image custom detection validation (181 ground-truth boxes; mAP@0.5 0.883; mAP@0.5:0.95 0.818), a 30-frame local CPU latency benchmark (903.2 ms mean total pipeline time), and qualitative depth predictions for 718 bounding boxes across 112 images. Depth MAE/MAPE remain unavailable because no independent tape-measured test points were recorded. The usability test has not been performed. The custom detection result is encouraging but is based on a small validation subset and should not be generalized to all real-world conditions. These results demonstrate that the evaluation pipeline and software stages have been exercised, but they do not yet establish metric depth accuracy or safe real-world navigation. The measured local CPU depth stage is the largest contributor to pipeline latency.

---

## Custom Dataset Preparation

### Dataset overview

- Phone images collected: 120
- Images auto-annotated using YOLOv8n during initial dataset preparation: 120
- Manually annotated validation subset: 30 images
- Ground-truth annotation files matched to validation images: 30
- Total manually annotated bounding boxes in validation subset: 181
- Empty-background images in validation subset: 3
- Invalid YOLO annotation rows: 0

### Validation subset class distribution

| Class | Original COCO Class ID | Ground-truth Bounding Boxes |
|---|---:|---:|
| Person | 0 | 71 |
| Bicycle | 1 | 1 |
| Car | 2 | 54 |
| Motorcycle | 3 | 37 |
| Truck | 7 | 12 |
| Traffic Light | 9 | 4 |
| Dog | 16 | 2 |
| **Total** | | **181** |

### Annotation and evaluation notes

- The 30-image validation subset uses manually created annotations, as confirmed by the user.
- The original COCO class IDs and class ordering were preserved.
- All 30 validation images have corresponding draft annotation files.
- The annotations have passed structural validation, with no invalid rows detected.
- These annotations are model-generated pseudo-labels, not independently verified ground truth.
- Therefore, they must not be used to claim independent precision, recall, or mAP results.
- The custom dataset is currently documented as a provisional evaluation resource.

## Phase 7 — Final Depth Calibration

Four objects were measured using a tape measure and used to calculate the updated depth calibration.

| Object | Actual distance | Predicted distance | Absolute error |
|---|---:|---:|---:|
| 1 | 2.00 m | 2.17 m | 0.17 m |
| 2 | 1.00 m | 0.86 m | 0.14 m |
| 3 | 0.50 m | 0.52 m | 0.02 m |
| 4 | 2.90 m | 3.29 m | 0.39 m |

**Calibration parameters**
- Scale (m): `0.014283320587401288`
- Offset (c): `0.16134094365725205`
- Calibration-fit MAE: `0.179 m`
- Calibration-fit MAPE: `9.98%`

The updated calibration was saved in `depth/calibration.json` with `provisional: false`. The `load_calibration()` function was executed successfully and returned the updated parameters.

**Limitation:** These metrics are calculated on the same four measurements used to fit the calibration. Independent validation across different scenes has not been performed.