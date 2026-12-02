import cv2

image_path = "test_data/test.jpeg"

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(f"Could not open: {image_path}")

print("Draw a tight rectangle around each object.")
print("Drag with mouse, then press ENTER to accept.")
print("Press C to stop.")

for i in range(1, 5):
    print(f"\nSelect object {i}")

    x, y, w, h = cv2.selectROI(
        "Drishti - Select Object",
        image,
        showCrosshair=True,
        fromCenter=False
    )

    if w == 0 or h == 0:
        print("Selection cancelled.")
        break

    x1, y1 = int(x), int(y)
    x2, y2 = int(x + w), int(y + h)

    print(f"Object {i}: ({x1}, {y1}, {x2}, {y2})")

cv2.destroyAllWindows()