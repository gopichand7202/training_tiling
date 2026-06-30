import os
import sys
import math
import psutil
import torch

def dynamically_profile_gpu_tflops(gpu_id=0):
    """
    Queries raw CUDA driver properties to mathematically approximate peak
    FP32 processing throughput (TFLOPS) for any NVIDIA card generation.
    """
    if not torch.cuda.is_available():
        return 15.0  # Normalized fallback processing baseline speed
        
    prop = torch.cuda.get_device_properties(gpu_id)
    major, minor = prop.major, prop.minor
    sm_version = (major, minor)
    num_sms = prop.multi_processor_count
    
    # Compute generic core scaling based on underlying generation architectures
    if sm_version >= (9, 0):    # Hopper Era (e.g., H100)
        cores_per_sm = 128
    elif sm_version >= (8, 9):  # Ada Lovelace Era (e.g., RTX 40-Series)
        cores_per_sm = 128
    elif sm_version >= (8, 0):  # Ampere Era (e.g., RTX 30-Series, A100)
        cores_per_sm = 128 if (major == 8 and minor == 6) else 64
    elif sm_version >= (7, 0):  # Volta / Turing Era (e.g., V100, RTX 20-Series)
        cores_per_sm = 64
    else:                       # Legacy Pascal & Below
        cores_per_sm = 128 if sm_version == (6, 1) else 64

    # Standard clock frequency baseline approximation (GHz)
    estimated_clock_ghz = 2.2 if major >= 8 else 1.5
    
    # Peak FP32 FLOPS Formula: SMs * Cores_Per_SM * Clock_Speed * 2 (Fused Multiply-Add)
    computed_tflops = (num_sms * cores_per_sm * (estimated_clock_ghz * 1e9) * 2) / 1e12
    return max(5.0, computed_tflops)


def convert_seconds_to_digital_clock(total_seconds):
    """
    Transforms plain decimal duration outputs into clean digital clock format (MM:SS).
    """
    if total_seconds <= 0 or math.isnan(total_seconds):
        return "N/A"
    minutes = int(total_seconds // 60)
    seconds = int(round(total_seconds % 60))
    
    if seconds == 60:
        minutes += 1
        seconds = 0
    return f"{minutes:02d}:{seconds:02d}"


def execute_universal_pipeline_sweep(orig_w, orig_h, total_images, overlap=0.10, world_size=2, batch_size=4, mem_fraction=0.40):
    print("=" * 100)
    print("         UNIVERSAL MACHINE LEARNING CONFIGURATION & TIMELINE OPTIMIZATION ENGINE        ")
    print("=" * 100)
    
    # 1. PROFILE ACTIVE RUNTIME HARDWARE INSTANCE
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        system_tflops = dynamically_profile_gpu_tflops(0)
    else:
        gpu_name = "CPU Slower Processing Simulation Node"
        vram_total_gb = 8.0
        system_tflops = 15.0
        
    host_ram_gb = psutil.virtual_memory().total / (1024**3)
    process_vram_limit_gb = vram_total_gb * mem_fraction
    effective_batch_per_process = max(1, batch_size // world_size)

    # 2. GENERALIZED MODEL ARCHITECTURE SCALING EQUATION
    # 2.4e-6 accounts for model weights + AdamW state tracking arrays + AMP forward matrices.
    # Yields the maximum allowable pixel density before hitting a hard CUDA OOM boundary wall.
    model_memory_coefficient = 2.4e-6
    max_safe_pixels_per_step = process_vram_limit_gb / (model_memory_coefficient * effective_batch_per_process)

    print(f"[Dynamic Environment Architecture Baseline]")
    print(f" • Active Computing Engine : {gpu_name}")
    print(f" • Hardware Capacity       : {vram_total_gb:.2f} GB Total VRAM | {host_ram_gb:.2f} GB Host System RAM")
    print(f" • Profile Througput Speed : ~{system_tflops:.1f} FP32 TFLOPS")
    print(f" • Active Allocation Limit : {process_vram_limit_gb:.2f} GB Usable VRAM Block ({mem_fraction*100:.0f}%)")
    print(f" • Hard System Pixel Cap   : {int(max_safe_pixels_per_step):,} pixels per execution pass")
    print("-" * 100)
    print(f"Sweeping matrix layouts for original source geometry: {orig_w}x{orig_h} px | Master Pool: {total_images:,} files")
    print("-" * 100)
    print(f"{'Grid':<8}{'Raw Sliced Crop':<18}{'Quantized Input':<18}{'Step Time':<14}{'Epoch Duration':<18}{'VRAM Status'}")
    print("-" * 100)

    valid_layouts = []

    # Systematically iterate combinations through grids (from 2x2 to 8x8 configurations)
    for r in range(2, 9):
        for c in range(2, 9):
            
            # Universal algebraic overlap cropping formula
            crop_w = math.ceil(orig_w / (1 + (c - 1) * (1 - overlap)))
            crop_h = math.ceil(orig_h / (1 + (r - 1) * (1 - overlap)))
            
            # Stride-32 quantization compliance conversion layer
            canvas_h = ((crop_h + 31) // 32) * 32
            canvas_w = ((crop_w + 31) // 32) * 32
            total_pixels_per_tile = canvas_h * canvas_w
            
            is_vram_safe = total_pixels_per_tile <= max_safe_pixels_per_step
            status_flag = "✅ SAFE" if is_vram_safe else "❌ OOM CRASH"
            
            if is_vram_safe:
                # Generalized execution timeline metrics calculation
                # 1.2e-9 represents the standardized algorithmic synchronization factor
                base_compute_seconds = 1.2e-9 * (total_pixels_per_tile * effective_batch_per_process) / system_tflops
                ddp_synchronization_overhead = 0.050  # 50ms inter-process messaging margin
                estimated_step_time = max(0.080, base_compute_seconds + ddp_synchronization_overhead)
                
                # Calculate processing milestones across the entire generated dataset pool
                tiles_generated_per_image = r * c
                total_tiled_files = total_images * tiles_generated_per_image
                total_steps_per_epoch = math.ceil(total_tiled_files / batch_size)
                
                total_epoch_seconds = total_steps_per_epoch * estimated_step_time
                clock_str = convert_seconds_to_digital_clock(total_epoch_seconds) + " (MM:SS)"
                step_ms_str = f"{estimated_step_time * 1000:.0f} ms"
                
                valid_layouts.append({
                    "rows": r, "cols": c, "qw": canvas_w, "qh": canvas_h, "rw": crop_w, "rh": crop_h,
                    "pixels": total_pixels_per_tile, "step_time": estimated_step_time, 
                    "epoch_secs": total_epoch_seconds, "total_files": total_tiled_files
                })
            else:
                step_ms_str = "N/A"
                clock_str = "OOM CRASH"
                
            print(f" {f'{r}x{c}':<7}{f'{crop_w}x{crop_h} px':<18}{f'{canvas_w}x{canvas_h} px':<18}{step_ms_str:<14}{clock_str:<18}{status_flag}")

    print("-" * 100)
    print("             COMPREHENSIVE RUNTIME SUMMARY RANKINGS (SORTED BY OPTIMAL RESOURCE USE)            ")
    print("-" * 100)
    
    if not valid_layouts:
        print(" ❌ CRITICAL: No safe layout combinations available. The input resolution saturates your VRAM limits.")
    else:
        # Sort safe configurations: Maximize pixel details (highest rank) while minimizing total file explosion splits
        valid_layouts.sort(key=lambda x: (-x['pixels'], x['total_files']))
        
        print(f"{'Rank':<6}{'Grid':<8}{'Model Input Shape':<22}{'Step Delay':<14}{'Clock Duration':<20}{'Generated Dataset Size'}")
        print("-" * 100)
        
        for idx, opt in enumerate(valid_layouts):
            rank = idx + 1
            grid_str = f"{opt['rows']}x{opt['cols']}"
            input_shape = f"{opt['qw']}x{opt['qh']} px"
            delay_str = f"{opt['step_time']*1000:.0f} ms"
            clock_duration = convert_seconds_to_digital_clock(opt['epoch_secs']) + " (MM:SS)"
            file_pool_str = f"{opt['total_files']:,} files"
            
            prefix = "🎯 " if rank == 1 else "  "
            print(f"{prefix}{rank:<4}{grid_str:<8}{input_shape:<22}{delay_str:<14}{clock_duration:<20}{file_pool_str:<16}")
            
        
    


if __name__ == "__main__":
    # Change these configurations to check parameters for any alternative setup instantly:
    INPUT_WIDTH = 4800
    INPUT_HEIGHT = 2744
    IMAGE_POOL_COUNT = 352
    SLICING_OVERLAP = 0.10
    
    # Pipeline Framework Arguments
    SYSTEM_WORLD_SIZE = 2
    SYSTEM_BATCH_SIZE = 2
    VRAM_CAPPING_FRACTION = 0.40  # Hard allocation boundary cap line

    execute_universal_pipeline_sweep(
        orig_w=INPUT_WIDTH,
        orig_h=INPUT_HEIGHT,
        total_images=IMAGE_POOL_COUNT,
        overlap=SLICING_OVERLAP,
        world_size=SYSTEM_WORLD_SIZE,
        batch_size=SYSTEM_BATCH_SIZE,
        mem_fraction=VRAM_CAPPING_FRACTION
    )