#labels count checker for sanity check after conversion
import os
import json
import cv2
import matplotlib.pyplot as plt

# ==============================================================================
# CONFIGURATION - TEST CASE FILES
# ==============================================================================
# Pick an image file name to test (e.g., '00008')
TEST_BASE_NAME = "00023"
IMAGE_EXTENSION = ".jpg"  # Change to .png if necessary

# Source Paths
RAW_IMAGE_PATH = os.path.join(r"D:\tiling\soda_a_yolo_format\images\train", f"{TEST_BASE_NAME}{IMAGE_EXTENSION}")
JSON_ANNO_PATH = os.path.join(r"D:\tiling\soda_a_yolo_format\Annotations\train", f"{TEST_BASE_NAME}.json") 
YOLO_LABEL_PATH = os.path.join(r"D:\tiling\soda_a_yolo_format\labels\train", f"{TEST_BASE_NAME}.txt")

# UPDATED: Hardcoded global class mapping exactly matching your 10-class conversion script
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
    "ignore"          # ID 9
]

def test_conversion_accuracy():
    # 1. Load the original canvas
    if not os.path.exists(RAW_IMAGE_PATH):
        print(f"Error: Target test image not found at {RAW_IMAGE_PATH}")
        return
        
    img = cv2.imread(RAW_IMAGE_PATH)
    h, w, _ = img.shape
    
    # Create two copy targets for visual comparison
    json_canvas = img.copy()
    yolo_canvas = img.copy()

    # ==========================================================================
    # 2. PARSE AND DRAW ORIGINAL JSON BOXES (RED BBOX)
    # ==========================================================================
    if os.path.exists(JSON_ANNO_PATH):
        with open(JSON_ANNO_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        annotations = data.get('annotations', [])
        
        for anno in annotations:
            poly = anno.get('poly', anno.get('segmentation', anno.get('bbox', None)))
            cat_id = anno.get('category_id')
            
            # Resolve class name safely from our updated list matching the ID directly
            class_name = SODA_A_CLASSES[cat_id] if cat_id is not None and cat_id < len(SODA_A_CLASSES) else "Unknown"
            
            if poly is not None and len(poly) >= 4:
                xs = poly[0::2]
                ys = poly[1::2]
                x1, x2 = int(min(xs)), int(max(xs))
                y1, y2 = int(min(ys)), int(max(ys))
                
                # Draw Red Box for JSON source
                cv2.rectangle(json_canvas, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(json_canvas, class_name, (x1, max(y1 - 10, 15)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    else:
        print(f"Warning: JSON file does not exist at {JSON_ANNO_PATH}")

    # ==========================================================================
    # 3. PARSE AND DRAW CONVERTED YOLO BOXES (GREEN BBOX)
    # ==========================================================================
    if os.path.exists(YOLO_LABEL_PATH):
        with open(YOLO_LABEL_PATH, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
                
            cls_id = int(parts[0])
            xc_norm = float(parts[1])
            yc_norm = float(parts[2])
            w_norm = float(parts[3])
            h_norm = float(parts[4])
            
            # Denormalize coordinates back to pixel space
            box_w = w_norm * w
            box_h = h_norm * h
            x1 = int((xc_norm * w) - (box_w / 2))
            y1 = int((yc_norm * h) - (box_h / 2))
            x2 = int(x1 + box_w)
            y2 = int(y1 + box_h)
            
            class_name = SODA_A_CLASSES[cls_id] if cls_id < len(SODA_A_CLASSES) else f"ID-{cls_id}"
            
            # Draw Green Box for YOLO output
            cv2.rectangle(yolo_canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(yolo_canvas, class_name, (x1, max(y1 - 10, 15)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    else:
        print(f"Warning: Converted YOLO text label file does not exist at {YOLO_LABEL_PATH}")

    # ==========================================================================
    # 4. PLOT SIDE-BY-SIDE EVALUATION WINDOW
    # ==========================================================================
    json_canvas_rgb = cv2.cvtColor(json_canvas, cv2.COLOR_BGR2RGB)
    yolo_canvas_rgb = cv2.cvtColor(yolo_canvas, cv2.COLOR_BGR2RGB)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 9))
    axes[0].imshow(json_canvas_rgb)
    axes[0].set_title(f"Original JSON Source Boxes (RED) - Count: {len(annotations)}")
    axes[0].axis('off')
    
    yolo_count = len(lines) if os.path.exists(YOLO_LABEL_PATH) else 0
    axes[1].imshow(yolo_canvas_rgb)
    axes[1].set_title(f"Converted YOLO Format Boxes (GREEN) - Count: {yolo_count}")
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.show()

    # Terminal integrity confirmation status
    print(f"Test Complete: Verified targets profile for case file '{TEST_BASE_NAME}'.")
    if os.path.exists(JSON_ANNO_PATH) and os.path.exists(YOLO_LABEL_PATH):
        print(f"→ JSON source objects vs YOLO converted lines: {len(annotations)} vs {yolo_count}")

if __name__ == "__main__":
    test_conversion_accuracy()