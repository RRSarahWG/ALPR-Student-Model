#!/usr/bin/env python3
"""
Run inference with YOLOv8 model.
Usage: python src/infer/run_infer.py --weights runs/detect/baseline/weights/best.pt --source data/ccpd_plate/images/val --device cpu
"""

import argparse
import json
import cv2
from pathlib import Path
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Run inference with baseline model")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained weights")
    parser.add_argument("--source", type=str, required=True, help="Path to images folder or video")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "gpu", "0", "1"], help="Device to use")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--out_dir", type=str, default="runs/preds", help="Output directory")
    
    args = parser.parse_args()
    
    # Load model
    model = YOLO(args.weights)
    
    # Get image paths
    source_path = Path(args.source)
    if source_path.is_dir():
        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG"}
        image_paths = sorted([f for f in source_path.iterdir() if f.suffix in image_extensions])
    else:
        image_paths = [source_path]
    
    if not image_paths:
        print(f"No images found in {args.source}")
        return
    
    print(f"Found {len(image_paths)} images")
    
    # Create output directory
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    all_results = []
    
    # Process each image
    for idx, image_path in enumerate(image_paths, 1):
        print(f"[{idx}/{len(image_paths)}] Processing {image_path.name}...", end=" ")
        
        try:
            # Run inference
            results = model.predict(
                source=str(image_path),
                device=args.device,
                conf=args.conf,
                imgsz=args.imgsz,
                verbose=False
            )
            
            # Load image for dimensions
            img = cv2.imread(str(image_path))
            h, w = img.shape[:2]
            
            detections = []
            if results and len(results) > 0:
                result = results[0]
                if result.boxes is not None and len(result.boxes) > 0:
                    for box in result.boxes:
                        xyxy = box.xyxy[0].tolist()
                        cls_id = int(box.cls[0])
                        conf_val = float(box.conf[0])
                        
                        detections.append({
                            "cls": cls_id,
                            "name": "plate",
                            "conf": conf_val,
                            "xyxy": xyxy
                        })
            
            result_entry = {
                "image": image_path.name,
                "width": w,
                "height": h,
                "detections": detections
            }
            all_results.append(result_entry)
            
            print(f"{len(detections)} detections")
        
        except Exception as e:
            print(f"Error: {e}")
    
    # Save JSON
    json_path = out_dir / "preds.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n=== Inference Complete ===")
    print(f"Results saved to: {out_dir}")


if __name__ == "__main__":
    main()
