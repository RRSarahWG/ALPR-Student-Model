#!/usr/bin/env python3
"""
Benchmark YOLOv8 CPU inference on a folder of images.
Usage: python bench_cpu.py --weights runs/detect/train/weights/best.pt --source data/ccpd_plate/images/val --imgsz 640 --conf 0.25 --warmup 5
"""

import argparse
import time
import psutil
import statistics
from pathlib import Path
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Benchmark YOLOv8 CPU inference")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained weights")
    parser.add_argument("--source", type=str, required=True, help="Path to images folder")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations")
    
    args = parser.parse_args()
    
    # Load model
    model = YOLO(args.weights)
    
    # Get image paths
    source_dir = Path(args.source)
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG"}
    image_paths = sorted([f for f in source_dir.iterdir() if f.suffix in image_extensions])
    
    if not image_paths:
        print(f"No images found in {args.source}")
        return
    
    # Get model size
    weights_path = Path(args.weights)
    model_size_mb = weights_path.stat().st_size / (1024 * 1024)
    
    print(f"Found {len(image_paths)} images")
    print(f"Model size: {model_size_mb:.2f} MB")
    print(f"Running warmup ({args.warmup} images)...")
    
    # Warmup
    for i in range(min(args.warmup, len(image_paths))):
        model.predict(
            source=str(image_paths[i]),
            device="cpu",
            conf=args.conf,
            imgsz=args.imgsz,
            verbose=False
        )
    
    print("Starting benchmark...")
    
    inference_times = []
    cpu_usages = []
    
    # Get process for CPU monitoring
    process = psutil.Process()
    
    # Benchmark
    for idx, image_path in enumerate(image_paths):
        # Get CPU usage before
        cpu_percent = process.cpu_percent(interval=0.01)
        
        # Run inference
        start_time = time.time()
        model.predict(
            source=str(image_path),
            device="cpu",
            conf=args.conf,
            imgsz=args.imgsz,
            verbose=False
        )
        end_time = time.time()
        
        # Calculate time in ms
        inference_time_ms = (end_time - start_time) * 1000
        inference_times.append(inference_time_ms)
        cpu_usages.append(cpu_percent)
        
        if (idx + 1) % 10 == 0:
            print(f"[{idx + 1}/{len(image_paths)}] completed")
    
    # Calculate statistics
    avg_time = statistics.mean(inference_times)
    median_time = statistics.median(inference_times)
    avg_fps = 1000 / avg_time if avg_time > 0 else 0
    avg_cpu = statistics.mean(cpu_usages) if cpu_usages else 0
    
    # Print summary
    print("\n" + "-" * 32)
    print(f"Total images processed: {len(image_paths)}")
    print(f"Average inference time (ms): {avg_time:.2f}")
    print(f"Median inference time (ms): {median_time:.2f}")
    print(f"Average FPS: {avg_fps:.2f}")
    print(f"Model size (MB): {model_size_mb:.2f}")
    print(f"Average CPU usage (%): {avg_cpu:.2f}")
    print("-" * 32)


if __name__ == "__main__":
    main()
