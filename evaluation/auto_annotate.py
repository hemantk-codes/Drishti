
from pathlib import Path
from ultralytics import YOLO
import cv2

# Project paths
BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "custom_dataset" / "images"
LABEL_DIR = BASE_DIR / "custom_dataset" / "labels_auto"
PREVIEW_DIR = BASE_DIR / "custom_dataset" / "previews_auto"

MODEL_PATH = BASE_DIR.parent / "yolov8n.pt"

# Drishti's relevant COCO classes (original COCO IDs)
TARGET_CLASSES = [0, 1, 2, 3, 5, 7, 9, 11, 13, 16, 24, 28, 56]

CONFIDENCE = 0.25
IMAGE_SIZE = 640

def main():
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"Image folder not found: {IMAGE_DIR}")

    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not images:
        print("No images found.")
        return

    model = YOLO(str(MODEL_PATH))

    print(f"Found {len(images)} images.")
    print("Generating initial annotations...")

    total_boxes = 0

    for index, image_path in enumerate(images, start=1):
        results = model.predict(
            source=str(image_path),
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            classes=TARGET_CLASSES,
            verbose=False
        )

        result = results[0]
        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        lines = []

        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())

                # Normalized YOLO format:
                # class_id x_center y_center width height
                x, y, w, h = box.xywhn[0].tolist()

                lines.append(
                    f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
                )

        # Create an empty file if no relevant object is detected
        label_path.write_text(
            "\n".join(lines),
            encoding="utf-8"
        )

        # Save visual preview for manual verification
        preview = result.plot()
        cv2.imwrite(
            str(PREVIEW_DIR / f"{image_path.stem}.jpg"),
            preview
        )

        total_boxes += len(lines)

        print(
            f"[{index}/{len(images)}] "
            f"{image_path.name}: {len(lines)} detections"
        )

    print("\nAuto-annotation completed!")
    print(f"Images processed: {len(images)}")
    print(f"Total predicted boxes: {total_boxes}")
    print(f"Labels saved to: {LABEL_DIR}")
    print(f"Previews saved to: {PREVIEW_DIR}")
    print("\nIMPORTANT: These are predictions, not verified ground truth.")

if __name__ == "__main__":
    main()
