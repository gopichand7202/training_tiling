import cv2
import glob
import psutil
import subprocess
import threading
import time
from pathlib import Path
from ultralytics import YOLO

# Resource tracking lists
resource_metrics = {
    'ram_usage': [],
    'gpu_util': [],
    'gpu_mem_used': [],
    'start_time': None,
    'end_time': None,
    'epochs': 0
}
monitoring = False

def get_gpu_memory():
    """Get GPU memory usage (MB)"""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu', 
             '--format=csv,nounits,noheader'], 
            capture_output=True, text=True, timeout=5
        )
        used, total, util = map(int, result.stdout.strip().split(', '))
        return used, total, util
    except:
        return 0, 0, 0

def get_ram_usage():
    """Get RAM usage percentage"""
    return psutil.virtual_memory().percent

def print_resources():
    """Print current GPU and RAM utilization"""
    ram_usage = get_ram_usage()
    gpu_used, gpu_total, gpu_util = get_gpu_memory()
    print(f"📊 Resources - RAM: {ram_usage:.1f}% | GPU: {gpu_used}/{gpu_total}MB ({gpu_util}%)")

def monitor_resources():
    """Background thread to monitor resources during training"""
    global monitoring
    while monitoring:
        ram = get_ram_usage()
        gpu_used, gpu_total, gpu_util = get_gpu_memory()
        
        resource_metrics['ram_usage'].append(ram)
        resource_metrics['gpu_util'].append(gpu_util)
        resource_metrics['gpu_mem_used'].append(gpu_used)
        
        time.sleep(2)  # Sample every 2 seconds

def print_average_resources():
    """Print average resources after training"""
    if not resource_metrics['ram_usage']:
        return
    
    avg_ram = sum(resource_metrics['ram_usage']) / len(resource_metrics['ram_usage'])
    avg_gpu_util = sum(resource_metrics['gpu_util']) / len(resource_metrics['gpu_util'])
    avg_gpu_mem = sum(resource_metrics['gpu_mem_used']) / len(resource_metrics['gpu_mem_used'])
    
    max_ram = max(resource_metrics['ram_usage'])
    max_gpu_util = max(resource_metrics['gpu_util'])
    max_gpu_mem = max(resource_metrics['gpu_mem_used'])
    
    # Calculate timing
    total_time = resource_metrics['end_time'] - resource_metrics['start_time']
    avg_time_per_epoch = total_time / resource_metrics['epochs'] if resource_metrics['epochs'] > 0 else 0
    
    print("\n" + "="*60)
    print("📈 TRAINING RESOURCE STATISTICS")
    print("="*60)
    print(f"RAM Usage       - Average: {avg_ram:.1f}% | Max: {max_ram:.1f}%")
    print(f"GPU Util        - Average: {avg_gpu_util:.1f}% | Max: {max_gpu_util:.1f}%")
    print(f"GPU Memory      - Average: {avg_gpu_mem:.0f}MB | Max: {max_gpu_mem:.0f}MB")
    print(f"Time per Epoch  - Average: {avg_time_per_epoch:.2f}s | Total: {total_time:.2f}s ({int(total_time)//60}m {int(total_time)%60}s)")
    print("="*60 + "\n")

def main():
    global monitoring
    
    # 1. Automatically scan the tiled dataset folder to find the size
    image_paths = glob.glob(r"D:\tiling\soda_a_tiled_equal_4_4_10_overlap\images\train\*.*")  
    if not image_paths:
        raise FileNotFoundError("No tiled images found! Check your path or ensure your preprocessing step ran successfully.")

    # Read the first available tile's exact shape
    sample_img = cv2.imread(image_paths[0])
    height, width, _ = sample_img.shape

    # 2. Automatically snap dimensions up to the nearest multiple of 32 (Crucial for YOLO architecture)
    train_height = ((height + 31) // 32) * 32  
    train_width = ((width + 31) // 32) * 32    

    print(f"📐 Dynamically Detected Tile Size: {width}x{height}")
    print(f"🛠️ Autotuned YOLO Input Size (Multiples of 32): {train_width}x{train_height}")
    print("🚀 Launching high-resolution training pipeline...")
    print_resources()

    # 3. Initialize your chosen YOLO model structure
    
    model = YOLO('yolo26n.pt')

    # Configuration
    num_epochs = 50
    resource_metrics['epochs'] = num_epochs

    # Start resource monitoring in background
    monitoring = True
    monitor_thread = threading.Thread(target=monitor_resources, daemon=True)
    monitor_thread.start()
    
    # Record start time
    resource_metrics['start_time'] = time.time()

    # 4. Execute configuration with optimized settings
    model.train(
        data='dataset_soda.yaml', 
        epochs=num_epochs, 
        imgsz=[train_height, train_width], # Pass the optimized dimensions here
        rect=True,                         # Enforces rectangular batching (no extra padding blocks)
        batch=2,                           # Safe baseline batch size for large tiles
        workers=2,                         # CPU threads for fast decoding (Change to 0 if Windows crashes on multiprocessing)
        cache=False,                       # Keeps system RAM safe from heavy caching
        device=0,                          # Target GPU ID
        amp=True,                          # Mixed Precision execution to conserve VRAM
        resume=True                        # Resume training from checkpoint
    )
    
    # Record end time
    resource_metrics['end_time'] = time.time()
    
    # Stop monitoring and print results
    monitoring = False
    monitor_thread.join(timeout=5)
    print_average_resources()

# CRITICAL WINDOWS FIX: This block prevents the "bootstrapping phase" crash loop
if __name__ == '__main__':
    main()