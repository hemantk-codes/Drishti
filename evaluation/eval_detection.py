""""
evaluation/eval_detection.py

Phase 7 of Drishti: object detection accuracy evaluation.

WHAT THIS SCRIPT DOES
----------------------
1. Runs YOLOv8n's built-in validation (model.val()) against the COCO128
   benchmark subset (auto-downloaded by ultralytics on first run).
2. Optionally validates a manually labelled real-world dataset.
3. Reports overall mAP@0.5 / mAP@0.5:0.95 / precision / recall and a
   per-class breakdown for Drishti's 13 relevant classes.

WHY model.val() AND NOT A HAND-ROLLED EVALUATOR
--------------------------------------------------
Ultralytics model.val() computes standard precision-recall metrics. This
script uses it rather than implementing a separate, non-standard evaluator.

CUSTOM DATASET REQUIREMENTS
---------------------------
Custom labels must use the pretrained model's original COCO class IDs.
Place images in evaluation/custom_dataset/images/ and matching YOLO label
files in evaluation/custom_dataset/labels/. Every image must have a matching
.txt file; an empty file is valid for an image with no relevant objects.

Do not use model-generated pseudo-labels as independent ground truth.
Manually verify labels before running custom validation.
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse

from detection.detector import RELEVANT_CLASSES

CUSTOM_DATASET_DIR = Path(__file__).parent / "custom_dataset"
CUSTOM_DATA_YAML = CUSTOM_DATASET_DIR / "data.yaml"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_model():
    from ultralytics import YOLO
    return YOLO("yolov8n.pt")


def print_class_order(model):
    print("\nPaste this list, IN THIS ORDER, into your labeling tool's class list:\n")
    for i in sorted(model.names.keys()):
        marker = "  <-- relevant" if model.names[i] in RELEVANT_CLASSES else ""
        print(f"  {i:2d}: {model.names[i]}{marker}")
    print(
        f"\n{len(RELEVANT_CLASSES)} of these 80 are marked relevant -- those are "
        "the only ones you need to actually draw boxes for."
    )


def _ensure_custom_data_yaml(model) -> bool:
    """
    Return True only when images and their corresponding label files exist.
    This prevents validation from silently running against an images-only
    folder or the separate labels_auto pseudo-label directory.
    """
    images_dir = CUSTOM_DATASET_DIR / "images"
    labels_dir = CUSTOM_DATASET_DIR / "labels"

    if not images_dir.is_dir():
        print(f"[eval_detection] Custom images folder not found: {images_dir}")
        return False
    if not labels_dir.is_dir():
        print(
            f"[eval_detection] Custom labels folder not found: {labels_dir}. "
            "Skipping custom validation; labels_auto is not accepted."
        )
        return False

    images = [
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    ]
    if not images:
        print("[eval_detection] No supported images found; skipping custom validation.")
        return False

    missing_labels = [p.name for p in images if not (labels_dir / f"{p.stem}.txt").is_file()]
    if missing_labels:
        preview = ", ".join(missing_labels[:5])
        more = " ..." if len(missing_labels) > 5 else ""
        print(
            f"[eval_detection] Missing {len(missing_labels)} matching label file(s): "
            f"{preview}{more}. Skipping custom validation."
        )
        return False

    if not CUSTOM_DATA_YAML.exists():
        import yaml

        names = {int(i): n for i, n in model.names.items()}
        content = {
            "path": str(CUSTOM_DATASET_DIR.resolve()),
            "train": "images",
            "val": "images",
            "names": names,
        }
        with open(CUSTOM_DATA_YAML, "w", encoding="utf-8") as f:
            yaml.safe_dump(content, f, sort_keys=False)
        print(f"[eval_detection] Generated {CUSTOM_DATA_YAML}")

    print(
        f"[eval_detection] Found {len(images)} image(s) with matching label files. "
        "Ensure labels are manually verified before interpreting metrics."
    )
    return True


def _print_custom_dataset_instructions():
    print(f"""
[eval_detection] Custom validation skipped because a complete labelled
dataset was not found at {CUSTOM_DATASET_DIR}.

Required folders:
  {CUSTOM_DATASET_DIR / 'images'}
  {CUSTOM_DATASET_DIR / 'labels'}

Each image must have a matching .txt label file. Empty label files are
valid for images containing no relevant objects. The labels_auto folder
is deliberately not used as ground truth.
""")


def summarize_metrics(metrics, model, label: str):
    print(f"\n=== {label} ===")
    print(f"  mAP@0.5       : {metrics.box.map50:.3f}")
    print(f"  mAP@0.5:0.95  : {metrics.box.map:.3f}")
    print(f"  Precision (mean over classes with instances): {metrics.box.mp:.3f}")
    print(f"  Recall    (mean over classes with instances): {metrics.box.mr:.3f}")

    try:
        class_idx = metrics.box.ap_class_index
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
        print(f"  [warn] Could not read per-class metrics: {e}")


def run_coco128(model):
    print("[eval_detection] Running validation against COCO128...")
    metrics = model.val(data="coco128.yaml", imgsz=640, verbose=False)
    summarize_metrics(metrics, model, "COCO128 (standardised benchmark subset)")


def run_custom(model):
    if not _ensure_custom_data_yaml(model):
        _print_custom_dataset_instructions()
        return
    print(f"[eval_detection] Running validation against {CUSTOM_DATA_YAML}...")
    metrics = model.val(data=str(CUSTOM_DATA_YAML), imgsz=640, verbose=False)
    summarize_metrics(metrics, model, "Custom real-world set (self-photographed, labelled)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detection accuracy evaluation (Phase 7).")
    parser.add_argument(
        "--print-classes", action="store_true",
        help="Print the 80-class COCO order to paste into a labeling tool, then exit.",
    )
    parser.add_argument(
        "--skip-coco128", action="store_true",
        help="Skip COCO128 and run only custom validation if valid labels are present.",
    )
    args = parser.parse_args()

    model = load_model()

    if args.print_classes:
        print_class_order(model)
        sys.exit(0)

    if not args.skip_coco128:
        run_coco128(model)

    run_custom(model)
