"""
evaluation/eval_detection.py

Phase 7 of Drishti: object detection accuracy evaluation.

WHAT THIS SCRIPT DOES
----------------------
1. Runs YOLOv8n's built-in validation (model.val()) against the COCO128
   benchmark subset (auto-downloaded by ultralytics on first run) -- a
   generic, standardised sanity check.
2. Runs the SAME validation against a second, real-world dataset you build
   yourself (see "SETTING UP YOUR CUSTOM DATASET" below) -- this is the one
   that actually proves the system works on real scenes Drishti will see,
   not just COCO's internet photos.
3. For both, reports overall mAP@0.5 / mAP@0.5:0.95 / precision / recall,
   AND a per-class breakdown restricted to the 13 classes Drishti actually
   cares about (detection/detector.py's RELEVANT_CLASSES) -- the other 67
   COCO classes are irrelevant noise for this project and are skipped.

WHY model.val() AND NOT A HAND-ROLLED EVALUATOR
--------------------------------------------------
mAP is defined via a precision-recall curve integrated across confidence
thresholds -- getting this right (and matching the standard COCO
definition an evaluator will recognise) is exactly what ultralytics'
model.val() already does correctly. Re-deriving it by hand invites subtle
bugs and a metric nobody outside this project would recognise as "mAP".
So instead of writing a custom evaluator, this script focuses its effort
on making YOUR real-world photos line up with model.val() cleanly (see
below) and then trusts the library for the actual math.

SETTING UP YOUR CUSTOM DATASET  (the ~100-150 self-photographed images)
--------------------------------------------------------------------------
The one thing that WILL break model.val() if you don't set it up right:
your custom dataset's label files must use the SAME class-ID numbering the
pretrained model already uses internally (COCO's 80-class order), not a
fresh 0..12 numbering for just "the classes we care about". If the IDs
don't line up, model.val() silently compares the wrong classes against
each other and every number it reports is meaningless.

The easiest fix: when you set up your labeling project, give it the FULL
80-class COCO list, in COCO's exact order -- even though you'll only ever
draw boxes for the 13 relevant ones. Unused classes just end up with zero
instances, which is fine and expected.

    Steps:
    1. Take ~100-150 phone photos of scenes Drishti will actually see
       (streets, hallways, rooms) -- vary distance, angle, lighting.
    2. Run:  python evaluation/eval_detection.py --print-classes
       and paste that exact ordered list into your labeling tool:
         - Roboflow (free tier, web-based, recommended): new Object
           Detection project -> Settings -> Classes -> add all 80, in
           that order.
         - LabelImg (local, no account): put the same 80 names, in that
           order, one per line, in predefined_classes.txt before you
           start annotating.
    3. Only draw boxes for objects in our 13 relevant classes -- ignore
       the rest, they just stay at zero instances.
    4. Export in YOLO format (Roboflow: "YOLOv8 PyTorch" export). You'll
       get an images/ folder and a labels/ folder.
    5. Drop them here:
           evaluation/custom_dataset/images/
           evaluation/custom_dataset/labels/
    6. Re-run this script -- it auto-generates the data.yaml for you the
       first time it finds evaluation/custom_dataset/images/.

Run with a single command from the project root:
    python evaluation/eval_detection.py
"""

# ---------------------------------------------------------------------------
# Make sure the project root (parent of evaluation/) is importable, so
# `from detection.detector import ...` resolves no matter what directory
# you happen to run this script from. Without this, `python
# evaluation/eval_detection.py` fails with ModuleNotFoundError, because
# Python only puts the SCRIPT's own directory on sys.path by default, not
# the repo root.
# ---------------------------------------------------------------------------
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse

from detection.detector import RELEVANT_CLASSES

CUSTOM_DATASET_DIR = Path(__file__).parent / "custom_dataset"
CUSTOM_DATA_YAML = CUSTOM_DATASET_DIR / "data.yaml"


def load_model():
    from ultralytics import YOLO
    # Fresh load here rather than importing detection.detector's global
    # _model: keeps this script standalone/runnable on its own, and avoids
    # any confusion between "the model as loaded for live inference" and
    # "the model as loaded for validation" (val() doesn't mutate it, but
    # keeping the two uses decoupled is simpler to reason about).
    return YOLO("yolov8n.pt")


def print_class_order(model):
    """
    Prints the full 80-class COCO order this model was trained on, so you
    can paste it directly into Roboflow/LabelImg's class list. This is
    the step that keeps your custom dataset's label IDs aligned with the
    model's own class IDs -- see the big docstring at the top of this file
    for why that matters.
    """
    print("\nPaste this list, IN THIS ORDER, into your labeling tool's class list:\n")
    for i in sorted(model.names.keys()):
        marker = "  <-- relevant" if model.names[i] in RELEVANT_CLASSES else ""
        print(f"  {i:2d}: {model.names[i]}{marker}")
    print(
        f"\n{len(RELEVANT_CLASSES)} of these 80 are marked relevant -- those are "
        f"the only ones you need to actually draw boxes for."
    )


def _ensure_custom_data_yaml(model) -> bool:
    """
    If evaluation/custom_dataset/images/ exists but data.yaml doesn't yet,
    generate it automatically using the model's own 80-class name list
    (see the module docstring -- this is what keeps class IDs aligned).
    Returns True if a usable data.yaml is ready to validate against.
    """
    images_dir = CUSTOM_DATASET_DIR / "images"
    if not images_dir.exists():
        return False

    if not CUSTOM_DATA_YAML.exists():
        import yaml

        names = {int(i): n for i, n in model.names.items()}
        content = {
            "path": str(CUSTOM_DATASET_DIR.resolve()),
            "train": "images",  # eval-only dataset: train and val both point
            "val": "images",    # at the same folder -- we never train on it.
            "names": names,
        }
        with open(CUSTOM_DATA_YAML, "w") as f:
            yaml.dump(content, f, sort_keys=False)
        print(f"[eval_detection] Generated {CUSTOM_DATA_YAML}")

    return True


def _print_custom_dataset_instructions():
    print(f"""
[eval_detection] No custom dataset found at {CUSTOM_DATASET_DIR} yet -- skipping
the real-world validation set for now.

To build it:
  1. Take ~100-150 phone photos of real scenes Drishti will see.
  2. Run:  python evaluation/eval_detection.py --print-classes
     and paste that list into your Roboflow/LabelImg project's class list,
     in that exact order.
  3. Label only the 13 relevant classes; export in YOLO format.
  4. Drop the export at:
         {CUSTOM_DATASET_DIR / 'images'}
         {CUSTOM_DATASET_DIR / 'labels'}
  5. Re-run this script -- the data.yaml is generated automatically.

(Full instructions are in the docstring at the top of this file.)
""")


def summarize_metrics(metrics, model, label: str):
    """
    Prints overall metrics, then a per-class table restricted to
    RELEVANT_CLASSES. Ultralytics' per-class arrays only include classes
    that had at least one ground-truth instance in the validation set --
    classes with zero instances are simply absent from those arrays, not
    reported as zero, so we track and call those out separately.
    """
    print(f"\n=== {label} ===")
    print(f"  mAP@0.5       : {metrics.box.map50:.3f}")
    print(f"  mAP@0.5:0.95  : {metrics.box.map:.3f}")
    print(f"  Precision (mean over classes with instances): {metrics.box.mp:.3f}")
    print(f"  Recall    (mean over classes with instances): {metrics.box.mr:.3f}")

    try:
        class_idx = metrics.box.ap_class_index  # which classes had ground truth
        ap50_per_class = metrics.box.ap50
        p_per_class = metrics.box.p
        r_per_class = metrics.box.r

        print(f"\n  {'class':16s} {'AP@0.5':>8s} {'Precision':>10s} {'Recall':>8s}")
        seen = set()
        for i, cid in enumerate(class_idx):
            name = model.names[int(cid)]
            if name not in RELEVANT_CLASSES:
                continue
            seen.add(name)
            print(f"  {name:16s} {ap50_per_class[i]:8.3f} {p_per_class[i]:10.3f} {r_per_class[i]:8.3f}")

        missing = RELEVANT_CLASSES - seen
        if missing:
            print(f"\n  (zero ground-truth instances in this set for: {', '.join(sorted(missing))})")

    except AttributeError as e:
        print(
            f"  [warn] Couldn't read per-class metrics ({e}). Your installed "
            f"ultralytics version may name these attributes differently. Run:\n"
            f"    python -c \"from ultralytics import YOLO; "
            f"m=YOLO('yolov8n.pt'); r=m.val(data='coco128.yaml'); print(dir(r.box))\"\n"
            f"  and share the output so this can be adjusted."
        )


def run_coco128(model):
    print("[eval_detection] Running validation against COCO128 (auto-downloads on first run)...")
    metrics = model.val(data="coco128.yaml", imgsz=640, verbose=False)
    summarize_metrics(metrics, model, "COCO128 (standardised benchmark subset)")


def run_custom(model):
    if not _ensure_custom_data_yaml(model):
        _print_custom_dataset_instructions()
        return
    print(f"[eval_detection] Running validation against {CUSTOM_DATA_YAML}...")
    metrics = model.val(data=str(CUSTOM_DATA_YAML), imgsz=640, verbose=False)
    summarize_metrics(metrics, model, "Custom real-world set (self-photographed, self-labeled)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detection accuracy evaluation (Phase 7).")
    parser.add_argument(
        "--print-classes", action="store_true",
        help="Print the 80-class COCO order to paste into Roboflow/LabelImg, then exit.",
    )
    parser.add_argument(
        "--skip-coco128", action="store_true",
        help="Skip the COCO128 benchmark run (e.g. re-running only the custom set after relabeling).",
    )
    args = parser.parse_args()

    model = load_model()

    if args.print_classes:
        print_class_order(model)
        sys.exit(0)

    if not args.skip_coco128:
        run_coco128(model)

    run_custom(model)
