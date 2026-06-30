from pathlib import Path
import cv2
from tqdm import tqdm
import math

# =====================================================
# CONFIG
# =====================================================
TILE_SIZE = None
ROWS = None
COLS = None
DEFAULT_ROWS = 4
DEFAULT_COLS = 4
OVERLAP_RATIO = 0.10
DEFAULT_OVERLAP_RATIO = 0.05

MIN_TILE_SIZE = 512
MAX_TILE_SIZE = 1536
MIN_VISIBLE_RATIO = 0.10
MIN_BOX_SIZE = 5

ROOT = Path(r"D:\tiling")
DATASET_ROOT = ROOT / "soda_a_yolo_format"
OUTPUT_ROOT = ROOT / "soda_a_tiled_equal_4_4_10_overlap"

# =====================================================
# READ YOLO LABELS
# =====================================================
def read_yolo_labels(label_path):
    labels = []
    if not label_path.exists():
        return labels

    with open(label_path, "r") as f:
        for line in f.readlines():
            values = line.strip().split()
            if len(values) != 5:
                continue
            cls = int(values[0])
            xc = float(values[1])
            yc = float(values[2])
            bw = float(values[3])
            bh = float(values[4])
            labels.append([cls, xc, yc, bw, bh])
    return labels

# =====================================================
# CHANGED: DETERMINISTIC PIXEL STEP SYSTEM
# =====================================================
def generate_grid_positions(img_h, img_w, rows, cols, effective_overlap_ratio):
    tile_w = math.ceil(img_w / (1 + (cols - 1) * (1 - effective_overlap_ratio)))
    tile_h = math.ceil(img_h / (1 + (rows - 1) * (1 - effective_overlap_ratio)))
    
    # CHANGED: Uniform pixel stride extraction completely prevents float layout drift
    x_positions = []
    for col in range(cols):
        if col == cols - 1:
            x_positions.append(img_w - tile_w)
        else:
            x_positions.append(round(col * (img_w - tile_w) / (cols - 1)))

    y_positions = []
    for row in range(rows):
        if row == rows - 1:
            y_positions.append(img_h - tile_h)
        else:
            y_positions.append(round(row * (img_h - tile_h) / (rows - 1)))

    return (tile_w, tile_h, x_positions, y_positions)

# =====================================================
# TILE IMAGE
# =====================================================
def tile_image(image_path, label_path, split_name, tile_size=None, overlap_ratio=None):
    effective_overlap_ratio = DEFAULT_OVERLAP_RATIO if overlap_ratio is None else overlap_ratio

    image = cv2.imread(str(image_path))
    if image is None:
        return 0

    img_h, img_w = image.shape[:2]
    labels = read_yolo_labels(label_path)
    boxes = []

    for cls, xc, yc, bw, bh in labels:
        # CHANGED: Use symmetrical fractional round bounds for global mapping profiles
        cx = xc * img_w
        cy = yc * img_h
        w = bw * img_w
        h = bh * img_h

        xmin = cx - (w / 2.0)
        ymin = cy - (h / 2.0)
        xmax = cx + (w / 2.0)
        ymax = cy + (h / 2.0)

        if w <= 0 or h <= 0:
            continue
        boxes.append((cls, xmin, ymin, xmax, ymax, w, h))

    effective_rows = DEFAULT_ROWS if ROWS is None else ROWS
    effective_cols = DEFAULT_COLS if COLS is None else COLS

    tile_w, tile_h, x_positions, y_positions = generate_grid_positions(
        img_h=img_h, img_w=img_w, rows=effective_rows, cols=effective_cols, effective_overlap_ratio=effective_overlap_ratio
    )

    print(f"{image_path.name} | Image={img_w}x{img_h} | Grid={effective_rows}x{effective_cols} | Tile={tile_w}x{tile_h}")

    tile_count = 0

    for y0 in y_positions:
        for x0 in x_positions:
            tile_xmax = min(x0 + tile_w, img_w)
            tile_ymax = min(y0 + tile_h, img_h)
            
            tile = image[y0:tile_ymax, x0:tile_xmax]
            
            actual_tile_w = tile_xmax - x0
            actual_tile_h = tile_ymax - y0

            tile_labels = []

            for cls, xmin, ymin, xmax, ymax, box_w, box_h in boxes:
                if xmax <= x0 or xmin >= tile_xmax or ymax <= y0 or ymin >= tile_ymax:
                    continue

                xmin_new = max(xmin, float(x0))
                ymin_new = max(ymin, float(y0))
                xmax_new = min(xmax, float(tile_xmax))
                ymax_new = min(ymax, float(tile_ymax))

                new_w = xmax_new - xmin_new
                new_h = ymax_new - ymin_new

                if new_w < MIN_BOX_SIZE or new_h < MIN_BOX_SIZE:
                    continue

                visible_ratio = (new_w * new_h) / (box_w * box_h)
                if visible_ratio < MIN_VISIBLE_RATIO:
                    continue

                # CHANGED: Core edge bounds calculated relative to local canvas anchors
                local_xmin = xmin_new - x0
                local_ymin = ymin_new - y0
                local_xmax = xmax_new - x0
                local_ymax = ymax_new - y0

                # CHANGED: Centers are built symmetrically using local tile offsets
                new_xc = (local_xmin + local_xmax) / (2.0 * actual_tile_w)
                new_yc = (local_ymin + local_ymax) / (2.0 * actual_tile_h)
                new_bw = (local_xmax - local_xmin) / actual_tile_w
                new_bh = (local_ymax - local_ymin) / actual_tile_h

                tile_labels.append(f"{cls} {new_xc:.6f} {new_yc:.6f} {new_bw:.6f} {new_bh:.6f}")

            tile_name = f"{image_path.stem}_tile_{tile_count}"
            image_out = OUTPUT_ROOT / "images" / split_name / f"{tile_name}.jpg"
            label_out = OUTPUT_ROOT / "labels" / split_name / f"{tile_name}.txt"

            cv2.imwrite(str(image_out), tile)

            with open(label_out, "w") as f:
                if tile_labels:
                    f.write("\n".join(tile_labels))

            tile_count += 1

    return tile_count

def process_split(split_name, image_dir, label_dir):
    image_files = sorted(list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png")))
    total_tiles = 0

    print(f"\nProcessing {split_name} — Images: {len(image_files)}")
    for image_path in tqdm(image_files):
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue

        tiles = tile_image(
            image_path=image_path,
            label_path=label_path,
            split_name=split_name,
            overlap_ratio=OVERLAP_RATIO
        )
        total_tiles += tiles

    print(f"\n{split_name}: {total_tiles} tiles generated successfully.")

def main():
    if (ROWS is None) != (COLS is None):
        raise ValueError("ROWS and COLS must both be specified or both be None")

    for split in ["train", "val"]:
        (OUTPUT_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)

    train_image_dir = DATASET_ROOT / "images" / "train"
    train_label_dir = DATASET_ROOT / "labels" / "train"
    val_image_dir = DATASET_ROOT / "images" / "val"
    val_label_dir = DATASET_ROOT / "labels" / "val"

    process_split("train", train_image_dir, train_label_dir)
    process_split("val", val_image_dir, val_label_dir)

if __name__ == "__main__":
    main()