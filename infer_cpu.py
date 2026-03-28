#!/usr/bin/env python3
"""
Run YOLOv8 detection on CPU and save results.
Usage: python infer_cpu.py --weights runs/detect/train/weights/best.pt --source data/ccpd_plate/images/val --out_dir runs/preds --conf 0.25 --imgsz 640
"""

import argparse
import json
import cv2
from pathlib import Path
from ultralytics import YOLO


def load_image(image_path):
    """Load image with OpenCV."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Failed to load image: {image_path}")
    return img


def draw_boxes(img, detections):
    """Draw bounding boxes on image."""
    h, w = img.shape[:2]
    for det in detections:
        x1, y1, x2, y2 = det["xyxy"]
        conf = det["conf"]
        label = f"{det['name']} {conf:.2f}"
        
        # Draw box
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        
        # Draw label
        cv2.putText(img, label, (int(x1), int(y1) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    return img


def run_inference(model, image_path, conf, imgsz):
    """Run inference on single image."""
    results = model.predict(
        source=str(image_path),
        device="cpu",
        conf=conf,
        imgsz=imgsz,
        verbose=False
    )
    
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
    
    return detections


def save_results(all_results, out_dir):
    """Save JSON predictions."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Save JSON
    json_path = out_dir / "preds.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    
    print(f"JSON saved to: {json_path}")


def main():
    parser = argparse.ArgumentParser(description="Run YOLOv8 detection on CPU")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained weights")
    parser.add_argument("--source", type=str, required=True, help="Path to images folder")
    parser.add_argument("--out_dir", type=str, default="runs/preds", help="Output directory")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    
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
    
    print(f"Found {len(image_paths)} images")
    
    # Create output directory
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    all_results = []
    
    # Process each image
    for idx, image_path in enumerate(image_paths, 1):
        print(f"[{idx}/{len(image_paths)}] Processing {image_path.name}...", end=" ")
        
        try:
            # Load image
            img = load_image(image_path)
            h, w = img.shape[:2]
            
            # Run inference
            detections = run_inference(model, image_path, args.conf, args.imgsz)
            
            # Save result
            result = {
                "image": image_path.name,
                "width": w,
                "height": h,
                "detections": detections
            }
            all_results.append(result)
            
            # Draw boxes if detections exist
            if detections:
                img = draw_boxes(img, detections)
            
            # Save image
            output_img_path = out_dir / image_path.name
            cv2.imwrite(str(output_img_path), img)
            
            print(f"{len(detections)} detections")
        
        except Exception as e:
            print(f"Error: {e}")
    
    # Save JSON
    save_results(all_results, out_dir)
    
    print(f"\n=== Inference Complete ===")
    print(f"Total images processed: {len(all_results)}")
    print(f"Results saved to: {out_dir}")


if __name__ == "__main__":
    main()
