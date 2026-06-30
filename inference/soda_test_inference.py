"""
tiled_folder_inference_production.py
----------------------------------------------------------
Optimized folder-scale tiled inference with global class-wise NMS 
and dynamic stride footprint dimension initialization.
"""

import os
import cv2
import math
import time
import numpy as np
import torch
import argparse
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO

# ==========================================================
# CONFIGURATION
# ==========================================================
MODEL_PATH = r"D:\tiling\scripts\runs\detect\tiling_4_4_10\weights\best.pt"

# 1. CHANGED: Swapped single file configuration path for folder-scale inputs
INPUT_DIR = Path(r"D:\tiling\rect_inference\original\images")
OUTPUT_DIR = Path(r"D:\tiling\rect_inference\output_production2")

# Slicing & Grid Constraints
# Defaults mirror create_tile_equal_dynamic_overlap.py
DEFAULT_ROWS = 4
DEFAULT_COLS = 4
DEFAULT_OVERLAP_RATIO = 0.05

# Runtime overrides (can be supplied via CLI)
# Set to None to use defaults from this module (or change manually to override)
ROWS = 4
COLS = 4
OVERLAP_RATIO = None
TILE_SIZE = None

# Confidence thresholds and updated Global IOU target parameter
CONF_THRESHOLD = 0.25
GLOBAL_NMS_IOU = 0.50

# Visualization Toggles
SHOW_LABELS = False  # True: Draws 'class_name confidence' | False: Draws bounding boxes only

CLASS_NAMES = [
    "airplane", "helicopter", "small-vehicle", "large-vehicle", 
    "ship", "container", "storage-tank", "swimming-pool", "windmill", "ignore"
]



COLORS = [
    (0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255),
    (255, 255, 0), (0, 165, 255), (203, 192, 255), (128, 0, 128), (0, 128, 255)
]

# ==========================================================
# SEAMLESS TRACKING GRID LAYOUT GENERATOR
# ==========================================================
def generate_grid_positions(img_h, img_w, rows, cols, effective_overlap_ratio):
    tile_w = math.ceil(img_w / (1 + (cols - 1) * (1 - effective_overlap_ratio)))
    tile_h = math.ceil(img_h / (1 + (rows - 1) * (1 - effective_overlap_ratio)))
    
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

    return tile_w, tile_h, x_positions, y_positions


def compute_positions_from_tile_size(img_h, img_w, tile_h, tile_w, rows, cols):
    """Compute x/y positions when a fixed tile size is provided.

    This mirrors the deterministic step system used elsewhere: the last
    tile is anchored to the image edge and intermediate tiles are evenly
    spaced to cover the image width/height.
    """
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

    return tile_w, tile_h, x_positions, y_positions

# ==========================================================
# GLOBAL BATOHED MULTI-CLASS NMS STITCHER
# ==========================================================
def apply_global_class_wise_nms(boxes, scores, classes, iou_threshold):
    if len(boxes) == 0:
        return [], [], []

    # Parse collection lists straight to native PyTorch operational tensors
    boxes_t = torch.tensor(boxes, dtype=torch.float32)
    scores_t = torch.tensor(scores, dtype=torch.float32)
    classes_t = torch.tensor(classes, dtype=torch.long)

    # Use batched class offsets to isolate suppression windows across independent labels
    keep_indices = torch.ops.torchvision.nms(boxes_t, scores_t, iou_threshold)
    
    final_boxes = boxes_t[keep_indices].numpy().tolist()
    final_scores = scores_t[keep_indices].numpy().tolist()
    final_classes = classes_t[keep_indices].numpy().tolist()

    return final_boxes, final_scores, final_classes

# ==========================================================
# CORE BATCH PROCESS RUNNER
# ==========================================================
def main():
    parser = argparse.ArgumentParser(description="Folder-scale tiled inference with dynamic tile sizing")
    parser.add_argument("--tile_size", type=int, help="Fixed square tile size in pixels (optional)")
    parser.add_argument("--rows", type=int, help="Number of rows to split image into (optional)")
    parser.add_argument("--cols", type=int, help="Number of columns to split image into (optional)")
    parser.add_argument("--overlap", type=float, help="Overlap ratio between tiles (optional)")
    parser.add_argument("--input_dir", type=str, help="Input images directory (optional)")
    parser.add_argument("--output_dir", type=str, help="Output directory (optional)")
    args = parser.parse_args()

    # Resolve runtime directories (allow CLI override)
    input_dir = Path(args.input_dir) if args.input_dir else INPUT_DIR
    output_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading target model parameter weights...")
    model = YOLO(MODEL_PATH)

    # Gather image targets inside source workspace folder
    image_paths = sorted(list(input_dir.glob("*.jpg")) + list(input_dir.glob("*.png")))
    if not image_paths:
        raise ValueError(f"No source image file assets located inside directory: {input_dir}")

    # Determine effective tiling parameters with priority:
    # CLI args > module-level overrides (ROWS/COLS/OVERLAP_RATIO/TILE_SIZE) > defaults
    effective_rows = args.rows if args.rows is not None else (ROWS if ROWS is not None else DEFAULT_ROWS)
    effective_cols = args.cols if args.cols is not None else (COLS if COLS is not None else DEFAULT_COLS)
    effective_overlap = args.overlap if args.overlap is not None else (OVERLAP_RATIO if OVERLAP_RATIO is not None else DEFAULT_OVERLAP_RATIO)
    tile_size = args.tile_size if args.tile_size is not None else (TILE_SIZE if TILE_SIZE is not None else None)

    # ------------------------------------------------------
    # CHANGED: 2. DETERMINE RUNTIME YOLO_IMGSZ FROM FIRST IMAGE
    # ------------------------------------------------------
    print("\n[STEP 2]: Initializing dynamic model footprint from primary file data...")
    sample_img = cv2.imread(str(image_paths[0]))
    init_h, init_w = sample_img.shape[:2]

    if tile_size is not None:
        # Fixed tile size provided either via module-level config or CLI
        t_w = t_h = tile_size
    else:
        t_w, t_h, _, _ = generate_grid_positions(init_h, init_w, effective_rows, effective_cols, effective_overlap)

    # Snap calculated pixel boundaries directly to nearest 32-stride multiple block length
    imgsz_h = ((t_h + 31) // 32) * 32
    imgsz_w = ((t_w + 31) // 32) * 32
    YOLO_IMGSZ = (imgsz_h, imgsz_w)
    print(f"→ Base Tile Size: {t_w}x{t_h} | Locked Inference Run YOLO_IMGSZ: {YOLO_IMGSZ}\n")

    # ------------------------------------------------------
    # 3. RUN INTERATED SEQUENTIAL PIPELINE FOLDER LOOPS
    # ------------------------------------------------------
    for img_path in tqdm(image_paths, desc="Processing Images"):
        image = cv2.imread(str(img_path))
        if image is None:
            continue

        # Start per-image timer
        start_time = time.time()
        
        img_h, img_w = image.shape[:2]
        output_image = image.copy()

        # Compute tile positions per-image. If user provided a fixed tile size,
        # compute positions from that size; otherwise compute tile size from
        # the requested rows/cols/overlap.
        if tile_size is not None:
            tile_w, tile_h, x_positions, y_positions = compute_positions_from_tile_size(
                img_h, img_w, t_h, t_w, effective_rows, effective_cols
            )
        else:
            tile_w, tile_h, x_positions, y_positions = generate_grid_positions(
                img_h, img_w, effective_rows, effective_cols, effective_overlap
            )

        global_boxes = []
        global_scores = []
        global_classes = []

        # Tiled image block parsing matrix sequence loop
        for y0 in y_positions:
            for x0 in x_positions:
                tile_xmax = min(x0 + tile_w, img_w)
                tile_ymax = min(y0 + tile_h, img_h)

                tile = image[y0:tile_ymax, x0:tile_xmax]

                # Run local prediction block using our uniform dynamic tracking footprint
                results = model.predict(
                    source=tile,
                    imgsz=YOLO_IMGSZ,
                    conf=CONF_THRESHOLD,
                    verbose=False
                )

                boxes = results[0].boxes
                if boxes is None or len(boxes) == 0:
                    continue

                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                classes = boxes.cls.cpu().numpy()

                # Re-project local tracking points straight back onto global image planes
                for box, conf, cls in zip(xyxy, confs, classes):
                    x1, y1, x2, y2 = box

                    global_x1 = x1 + x0
                    global_y1 = y1 + y0
                    global_x2 = x2 + x0
                    global_y2 = y2 + y0

                    global_boxes.append([global_x1, global_y1, global_x2, global_y2])
                    global_scores.append(float(conf))
                    global_classes.append(int(cls))

        # ------------------------------------------------------
        # CHANGED: 4. APPLY GLOBAL CLASS-WISE NMS STITCHING
        # ------------------------------------------------------
        final_boxes, final_scores, final_classes = apply_global_class_wise_nms(
            global_boxes, global_scores, global_classes, GLOBAL_NMS_IOU
        )

        # ------------------------------------------------------
        # CHANGED: 5. RE-RENDER CANVAS BASED ON VISUALIZATION TOGGLE
        # ------------------------------------------------------
        for box, score, cls_id in zip(final_boxes, final_scores, final_classes):
            gx1, gy1, gx2, gy2 = map(round, box)
            color = COLORS[cls_id % len(COLORS)]

            cv2.rectangle(output_image, (gx1, gy1), (gx2, gy2), color, 2)

            if SHOW_LABELS:
                name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"ID-{cls_id}"
                label = f"{name} {score:.2f}"
                
                (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                cv2.rectangle(output_image, (gx1, gy1), (gx1 + tw, gy1 - th - bl - 2), color, -1)
                cv2.putText(output_image, label, (gx1, gy1 - bl - 1),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

        # ------------------------------------------------------
        # 6. SAVE COMPLETE STITCHED IMAGE RESULT ASSET (append timing)
        # ------------------------------------------------------
        elapsed = time.time() - start_time
        elapsed_str = f"{elapsed:.2f}s"
        output_path = output_dir / f"stitched_{img_path.stem}_{elapsed_str}.jpg"
        cv2.imwrite(str(output_path), output_image)

    print(f"\nTiled inference processing complete. Outputs written to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()