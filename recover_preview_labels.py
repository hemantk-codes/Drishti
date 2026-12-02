
from pathlib import Path
import cv2
import numpy as np

# Input: annotated preview images
INPUT_DIR = Path("evaluation/custom_dataset/previews_auto")

# Output: recovered YOLO annotations
OUTPUT_DIR = Path("evaluation/custom_dataset/labels_recovered")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# COCO class IDs
# person=0, car=2, motorcycle=3, truck=7
CLASS_IDS = {
    "person": 0,
    "car": 2,
    "motorcycle": 3,
    "truck": 7,
}

# Approximate HSV colour ranges for the visible box borders
COLOUR_RANGES = {
    0: [(np.array([100, 150, 100]), np.array([130, 255, 255]))],
    2: [(np.array([0, 0, 180]), np.array([180, 55, 255]))],
    3: [(np.array([70, 100, 100]), np.array([100, 255, 255]))],
    7: [(np.array([20, 100, 100]), np.array([40, 255, 255]))],
}


def extract_boxes(image, class_id):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

    for lower, upper in COLOUR_RANGES[class_id]:
        mask |= cv2.inRange(hsv, lower, upper)

    # Find coloured border components
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []
    height, width = image.shape[:2]

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        # Ignore small text fragments and label backgrounds
        if w < 35 or h < 35:
            continue

        # Require a plausible rectangular object region
        if w * h < 2500:
            continue

        # Normalized YOLO coordinates
        xc = (x + w / 2) / width
        yc = (y + h / 2) / height
        nw = w / width
        nh = h / height

        boxes.append((class_id, xc, yc, nw, nh))

    return boxes


def main():
    images = [
        p for p in INPUT_DIR.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if not images:
        print("No preview images found:", INPUT_DIR)
        return

    for path in images:
        image = cv2.imread(str(path))

        if image is None:
            print("Could not read:", path.name)
            continue

        annotations = []

        for class_id in CLASS_IDS.values():
            annotations.extend(extract_boxes(image, class_id))

        output_file = OUTPUT_DIR / f"{path.stem}.txt"

        with output_file.open("w", encoding="utf-8") as f:
            for row in annotations:
                f.write(
                    f"{row[0]} {row[1]:.6f} {row[2]:.6f} "
                    f"{row[3]:.6f} {row[4]:.6f}\n"
                )

        print(f"{path.name}: recovered {len(annotations)} candidate boxes")

    print("\nRecovery finished. Inspect labels_recovered before evaluation.")


if __name__ == "__main__":
    main()
