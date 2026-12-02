import csv
import cv2
import numpy as np

from depth.depth_estimator import (
    estimate_depth,
    get_object_distance,
    calibrate,
    relative_to_meters,
)

IMAGE_PATH = "test_data/test.jpeg"

OBJECTS = [
    {"name": "Object 1", "real_m": 2.0,
     "bbox": (390, 342, 673, 744)},

    {"name": "Object 2", "real_m": 1.0,
     "bbox": (779, 439, 875, 725)},

    {"name": "Object 3", "real_m": 0.5,
     "bbox": (0, 532, 216, 744)},

    {"name": "Object 4", "real_m": 2.5,
     "bbox": (196, 112, 343, 237)},
]

frame = cv2.imread(IMAGE_PATH)

if frame is None:
    raise FileNotFoundError(f"Cannot read {IMAGE_PATH}")

height, width = frame.shape[:2]

print(f"Image dimensions: {width} x {height}")

for obj in OBJECTS:
    x1, y1, x2, y2 = obj["bbox"]

    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Invalid bounding box: {obj}")

    if x1 == 0 or y1 == 0 or x2 == width or y2 == height:
        print(f"WARNING: {obj['name']} touches image boundary.")

print("\nRunning Depth Anything V2...")

depth_map = estimate_depth(frame)

ref_points = []

for obj in OBJECTS:
    relative = get_object_distance(depth_map, obj["bbox"])

    if not np.isfinite(relative):
        raise ValueError(f"Invalid depth for {obj['name']}")

    ref_points.append((relative, obj["real_m"]))

    print(
        f"{obj['name']}: "
        f"relative_depth={relative:.5f}, "
        f"actual={obj['real_m']:.2f}m"
    )

calibration = calibrate(ref_points)

print("\nNEW CALIBRATION")
print("----------------")
print(f"Scale (m): {calibration['m']:.10f}")
print(f"Offset (c): {calibration['c']:.10f}")

print("\nCalibration fit check:")
for obj, (relative, actual) in zip(OBJECTS, ref_points):
    predicted = relative_to_meters(relative, calibration)

    print(
        f"{obj['name']}: "
        f"actual={actual:.2f}m, "
        f"predicted={predicted:.2f}m"
    )

print("\nCalibration calculated successfully.")
print("Existing calibration.json has NOT been changed.")