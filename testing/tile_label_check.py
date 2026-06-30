import cv2
import matplotlib.pyplot as plt
from pathlib import Path

# =====================================================
# CONFIG
# =====================================================

TILED_DATASET_ROOT = Path(r"D:\tiling\soda_a_tiled_equal_4_4_10_overlap")

SPLIT = "train"

# Example:
# "00001_tile_2.jpg"
TILE_IMAGE_NAME = "01931_tile_14.jpg"

CLASS_NAMES = [
    "airplane",
    "helicopter",
    "small-vehicle",
    "large-vehicle",
    "ship",
    "container",
    "storage-tank",
    "swimming-pool",
    "windmill",
    "ignore",
]


# =====================================================
# VISUALIZE TILED LABELS
# =====================================================
def verify_single_tile():

    image_path = (
        TILED_DATASET_ROOT /
        "images" /
        SPLIT /
        TILE_IMAGE_NAME
    )

    label_path = (
        TILED_DATASET_ROOT /
        "labels" /
        SPLIT /
        f"{Path(TILE_IMAGE_NAME).stem}.txt"
    )

    print(f"\nImage : {image_path}")
    print(f"Label : {label_path}")

    if not image_path.exists():
        print("Tile image not found.")
        return

    image = cv2.imread(str(image_path))

    if image is None:
        print("Failed to read image.")
        return

    img_h, img_w = image.shape[:2]

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    box_count = 0

    if label_path.exists():

        with open(label_path, "r") as f:

            for line in f.readlines():

                parts = line.strip().split()

                if len(parts) != 5:
                    continue

                cls_id = int(parts[0])

                xc = float(parts[1])
                yc = float(parts[2])
                bw = float(parts[3])
                bh = float(parts[4])

                # YOLO -> pixel coordinates
                x1 = round((xc - bw / 2.0) * img_w)
                y1 = round((yc - bh / 2.0) * img_h)

                x2 = round((xc + bw / 2.0) * img_w)
                y2 = round((yc + bh / 2.0) * img_h)

                x1 = max(0, x1)
                y1 = max(0, y1)

                x2 = min(img_w - 1, x2)
                y2 = min(img_h - 1, y2)

                cv2.rectangle(
                    image_rgb,
                    (x1, y1),
                    (x2, y2),
                    (255, 0, 0),
                    2,
                )

                label = (
                    CLASS_NAMES[cls_id]
                    if cls_id < len(CLASS_NAMES)
                    else str(cls_id)
                )

                cv2.putText(
                    image_rgb,
                    label,
                    (x1, max(y1 - 5, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 0),
                    1,
                    cv2.LINE_AA,
                )

                box_count += 1

    else:
        print("No label file found.")

    print(f"Image Size : {img_w} x {img_h}")
    print(f"Boxes Found: {box_count}")

    plt.figure(figsize=(12, 12))

    plt.imshow(image_rgb)

    plt.title(
        f"{TILE_IMAGE_NAME}\n"
        f"Boxes: {box_count}"
    )

    plt.axis("off")

    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    verify_single_tile()