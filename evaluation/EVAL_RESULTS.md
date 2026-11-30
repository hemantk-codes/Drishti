# Drishti — Evaluation Results

*(Phase 7. Every number below should come from actually running the scripts in
`evaluation/` — replace every `TODO` with real output, don't hand-type numbers.)*

---

## 1. Detection accuracy

**How this was produced:**
```
python evaluation/eval_detection.py
```

### 1a. COCO128 (standardised benchmark subset)

| Metric | Value |
|---|---|
| mAP@0.5 | 0.605 |
| mAP@0.5:0.95 | 0.445 |
| Mean precision | 0.639 |
| Mean recall | 0.536 |

Per-class (relevant classes only):

| Class | AP@0.5 | Precision | Recall |
|---|---|---|---|
| person | TODO | TODO | TODO |
| bicycle | TODO | TODO | TODO |
| car | TODO | TODO | TODO |
| motorcycle | TODO | TODO | TODO |
| bus | TODO | TODO | TODO |
| truck | TODO | TODO | TODO |
| traffic light | TODO | TODO | TODO |
| stop sign | TODO | TODO | TODO |
| bench | TODO | TODO | TODO |
| chair | TODO | TODO | TODO |
| dog | TODO | TODO | TODO |
| backpack | TODO | TODO | TODO |
| suitcase | TODO | TODO | TODO |

*(Any class with zero instances in COCO128 will be absent from the script's
output rather than shown as zero — note which ones here, if any, and why
that's expected for a 128-image subset.)*

### 1b. Custom real-world set (self-photographed, self-labeled)

- Number of images: TODO (target ~100-150)
- Number of labeled instances: TODO

| Metric | Value |
|---|---|
| mAP@0.5 | TODO |
| mAP@0.5:0.95 | TODO |
| Mean precision | TODO |
| Mean recall | TODO |

Per-class (relevant classes only): TODO — same table shape as above.

**Why both sets matter:** COCO128 is a standardised sanity check; the
self-photographed set is what actually proves the system works on the kind
of real-world scenes (Indian streets/hallways/rooms, specific lighting and
camera) Drishti is meant to handle — that's the number to lead with in the
viva.

---

## 2. Depth accuracy

**How this was produced:**
```
python evaluation/eval_depth.py
```

- Number of tape-measured test points: TODO (target 20-30)
- **These points are DIFFERENT objects from the Phase 2 calibration
  points** (chair/desk/bed/shelf) — calibration objects were used to FIT
  the relative→metres conversion; testing against them again would measure
  how well the fit remembers its own training data, not real accuracy.

| Metric | Value |
|---|---|
| MAE (Mean Absolute Error) | TODO m |
| MAPE (Mean Absolute % Error) | TODO % |

![Predicted vs real distance](depth_accuracy_plot.png)

**Known limitation:** the relative-depth → metres calibration is a single
global linear fit (see `depth/depth_estimator.py`'s `calibrate()`
docstring), valid roughly within the distance range it was fit on. Note
here if error visibly grows at the far end of your test range — that's an
expected, defensible limitation, not a bug.

---

## 3. Latency

**How this was produced:**
```
python evaluation/eval_latency.py
```

- Number of frames: TODO (default 30)
- Test images used: TODO (list or describe them)

| Stage | Mean (ms) | Median (ms) | p95 (ms) |
|---|---|---|---|
| Detection (YOLOv8n) | 52.1 | 47.2 | 72.1 |
| Depth (Depth Anything V2 / MiDaS) | 850.3 | 835.9 | 970.0 |
| Fusion (scoring + debounce) | 0.7 | 0.7 | 1.1 |
| **Total** | 903.2 | 883.6 | 1021.9 |

![Latency per stage](latency_chart.png)

**Context:** Phase 6's phone/WiFi demonstration via Cloudflare tunnel
was previously reported at approximately 450 ms end-to-end. The Phase 7
local CPU benchmark measured 903.2 ms mean pipeline latency over 30 frames.
These figures are not directly comparable and require verification of
the measurement conditions, model configuration, and timing boundaries
before drawing performance conclusions.

---

## 4. Real-world usability test (qualitative)

*(Fill in by hand after recording: a volunteer navigates a short obstacle
course with eyes closed, guided only by the system's spoken audio.)*

- **Course setup:** TODO (describe the obstacles, path length, environment)
- **Number of runs:** TODO
- **Success rate:** TODO (completed without contact / with minor contact / failed)
- **Near-misses:** TODO (moments the system caught late, or the volunteer
  had to slow down/stop and wait for guidance)
- **Volunteer's subjective feedback:** TODO (clarity of announcements,
  timing, any confusing or contradictory guidance)
- **Video/recording:** TODO (link or filename, for the demo video in Phase 10)

---

## 5. Summary

*(One short paragraph once all sections above are filled in: does this
system meet a "good enough for a real-time safety demo" bar? Where's the
weakest link — detection, depth, latency, or the fusion logic itself?)*

TODO

## Custom Dataset Preparation — Provisional Results

### Qualitative Depth Processing

- Street images processed: 112
- Bounding boxes processed: 718
- Depth predictions saved to: `evaluation/depth_predictions_qualitative.csv`
- Depth inference was performed once per image, with the resulting depth map reused for its bounding boxes.
- Predictions are qualitative and are not independent ground-truth accuracy measurements.

### Dataset Overview
- Phone images collected: 120
- Images auto-annotated using YOLOv8n: 120
- Validation subset selected: 30 images
- Draft annotation files in validation subset: 30
- Total predicted bounding boxes in validation subset: 181
- Invalid YOLO annotation rows: 0

### Validation Subset Class Distribution

| Class | Original COCO Class ID | Predicted Bounding Boxes |
|---|---:|---:|
| Person | 0 | 71 |
| Bicycle | 1 | 1 |
| Car | 2 | 54 |
| Motorcycle | 3 | 37 |
| Truck | 7 | 12 |
| Traffic Light | 9 | 4 |
| Dog | 16 | 2 |
| **Total** | | **181** |

### Annotation and Evaluation Notes
- Annotations were initially generated automatically using the YOLOv8n model.
- The original COCO class IDs and class ordering were preserved.
- All 30 validation images have corresponding draft annotation files.
- The annotations have passed structural validation, with no invalid rows detected.
- These annotations are model-generated pseudo-labels, not independently verified ground truth.
- Therefore, they must not be used to claim independent precision, recall, or mAP results.
- The custom dataset is currently documented as a provisional evaluation resource.