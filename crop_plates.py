#!/usr/bin/env python3
"""
Crop license plates from validation images based on preds.json.
Usage: python crop_plates.py --preds runs/preds/preds.json --images_dir data/ccpd_plate/images/val --out_dir runs/crops --min_conf 0.25
"""

import argparse
import csv
import json
import cv2
import warnings
from pathlib import Path


def load_predictions(preds_json):
    """Load predictions from JSON file."""
    with open(preds_json, "r") as f:
        return json.load(f)


def clamp_bbox(bbox, height, width):
    """Clamp bounding box to image boundaries."""
    x1, y1, x2, y2 = bbox
    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(width, int(x2))
    y2 = min(height, int(y2))
    return x1, y1, x2, y2


def crop_plate(img, bbox):
    """Crop a plate region from image and return crop."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = clamp_bbox(bbox, h, w)
    
    if x2 <= x1 or y2 <= y1:
        return None
    
    crop = img[y1:y2, x1:x2]
    return crop


def main():
    parser = argparse.ArgumentParser(description="Crop plates from validation images")
    parser.add_argument("--preds", type=str, required=True, help="Path to preds.json")
    parser.add_argument("--images_dir", type=str, required=True, help="Path to images directory")
    parser.add_argument("--out_dir", type=str, default="runs/crops", help="Output directory")
    parser.add_argument("--min_conf", type=float, default=0.25, help="Minimum confidence threshold")
    
    args = parser.parse_args()
    
    # Load predictions
    preds = load_predictions(args.preds)
    
    # Create output directory
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    images_dir = Path(args.images_dir)
    
    # CSV writer
    csv_path = out_dir / "crops.csv"
    csv_rows = []
    
    total_crops = 0
    skipped_images = 0
    
    # Process each prediction
    for pred_entry in preds:
        image_name = pred_entry["image"]
        image_path = images_dir / image_name
        
        # Check if image exists
        if not image_path.exists():
            warnings.warn(f"Image not found: {image_path}")
            skipped_images += 1
            continue
        
        # Load image
        img = cv2.imread(str(image_path))
        if img is None:
            warnings.warn(f"Failed to load image: {image_path}")
            skipped_images += 1
            continue
        
        h, w = img.shape[:2]
        
        # Process detections
        detections = pred_entry.get("detections", [])
        
        for idx, det in enumerate(detections):
            conf = det["conf"]
            
            # Skip if below threshold
            if conf < args.min_conf:
                continue
            
            bbox = det["xyxy"]
            
            # Crop plate
            crop = crop_plate(img, bbox)
            if crop is None:
                continue
            
            # Generate crop filename
            stem = image_path.stem
            crop_name = f"{stem}__crop_{idx:02d}__conf_{conf:.2f}.jpg"
            crop_path = out_dir / crop_name
            
            # Save crop
            cv2.imwrite(str(crop_path), crop)
            
            # Record in CSV
            x1, y1, x2, y2 = clamp_bbox(bbox, h, w)
            csv_rows.append({
                "crop_file": crop_name,
                "source_image": image_name,
                "conf": f"{conf:.4f}",
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2
            })
            
            total_crops += 1
    
    # Write CSV
    if csv_rows:
        with open(csv_path, "w", newline="") as f:
            fieldnames = ["crop_file", "source_image", "conf", "x1", "y1", "x2", "y2"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)
    
    print(f"\n=== Cropping Complete ===")
    print(f"Total crops saved: {total_crops}")
    print(f"Skipped images: {skipped_images}")
    print(f"CSV saved to: {csv_path}")
    print(f"Crops saved to: {out_dir}")


if __name__ == "__main__":
    main()
