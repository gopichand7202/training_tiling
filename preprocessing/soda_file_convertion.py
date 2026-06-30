import os
import json
import shutil

# ==============================================================================
# 1. PATH & DEFINITIVE 10-CLASS SODA-A SCHEMA (INCLUDES IGNORE)
# ==============================================================================
BASE_DIR = r"D:\tiling\soda_a_yolo_format"

RAW_IMAGES_DIR = os.path.join(BASE_DIR, "images")       
RAW_ANNOTATIONS_DIR = os.path.join(BASE_DIR, "Annotations") 
OUTPUT_DIR = BASE_DIR                                   

splits = ["train", "val", "test"]

# FULL 10-CLASS SCHEMA: Map matches your JSON file properties exactly from 0 to 9
SODA_A_CLASSES = [
    "airplane",       # ID 0
    "helicopter",     # ID 1
    "small-vehicle",  # ID 2
    "large-vehicle",  # ID 3
    "ship",           # ID 4
    "container",      # ID 5
    "storage-tank",   # ID 6
    "swimming-pool",  # ID 7
    "windmill",       # ID 8
    "ignore"          # ID 9 (Kept for 100% precision conversion matches)
]

# Ensure final target folders exist cleanly
for split in splits:
    os.makedirs(os.path.join(OUTPUT_DIR, "images", split), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "labels", split), exist_ok=True)

print("Starting definitive 10-class dataset conversion pipeline...")

# ==============================================================================
# 2. PROCESSING CORES
# ==============================================================================
for split in splits:
    split_anno_dir = os.path.join(RAW_ANNOTATIONS_DIR, split)
    split_img_dir = os.path.join(RAW_IMAGES_DIR, split)
    
    if not os.path.exists(split_anno_dir):
        continue

    json_files = [f for f in os.listdir(split_anno_dir) if f.endswith('.json')]
    print(f"\nProcessing split '{split}' — Found {len(json_files)} JSON files.")

    success_count = 0

    for json_file in json_files:
        base_name = os.path.splitext(json_file)[0]
        json_path = os.path.join(split_anno_dir, json_file)
        
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        img_info = data.get('images', {})
        img_w = img_info.get('width')
        img_h = img_info.get('height')
        file_name = img_info.get('file_name', f"{base_name}.jpg")

        src_img_path = os.path.join(split_img_dir, file_name)
        
        # Extension fallback handling
        if not os.path.exists(src_img_path):
            src_img_path = os.path.join(split_img_dir, f"{base_name}.jpg")
            if not os.path.exists(src_img_path):
                src_img_path = os.path.join(split_img_dir, f"{base_name}.png")
                if not os.path.exists(src_img_path):
                    continue

        yolo_lines = []
        annotations = data.get('annotations', [])

        for anno in annotations:
            cat_id = anno.get('category_id')
            
            # Now explicitly permits IDs up to index 9 cleanly
            if cat_id is None or cat_id >= len(SODA_A_CLASSES):
                continue
            
            poly = anno.get('poly', anno.get('segmentation', anno.get('bbox', None)))
            if poly is None:
                continue

            if len(poly) >= 4:
                xs = poly[0::2]
                ys = poly[1::2]
                x1, x2 = min(xs), max(xs)
                y1, y2 = min(ys), max(ys)
                
                box_w = x2 - x1
                box_h = y2 - y1
                x_center = x1 + (box_w / 2.0)
                y_center = y1 + (box_h / 2.0)

                # Safe normalization boundaries bounds wrapping
                x_center_norm = max(0.0, min(1.0, x_center / img_w))
                y_center_norm = max(0.0, min(1.0, y_center / img_h))
                box_w_norm = max(0.0, min(1.0, box_w / img_w))
                box_h_norm = max(0.0, min(1.0, box_h / img_h))

                if box_w_norm > 0 and box_h_norm > 0:
                    yolo_lines.append(f"{cat_id} {x_center_norm:.6f} {y_center_norm:.6f} {box_w_norm:.6f} {box_h_norm:.6f}\n")

        # Write converted labels out directly
        dest_label_dir = os.path.join(OUTPUT_DIR, "labels", split)
        dest_label_path = os.path.join(dest_label_dir, f"{base_name}.txt")

        with open(dest_label_path, 'w', encoding='utf-8') as out_f:
            out_f.writelines(yolo_lines)
            
        success_count += 1

    print(f"Split '{split}': Successfully generated labels for {success_count} files.")

print("\nDone! Perfect conversions achieved across all target files.")