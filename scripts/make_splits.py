#!/usr/bin/env python3
"""
Create train/val splits with symlinks (or copies on Windows if symlinks fail).
Usage: python scripts/make_splits.py --images_dir CCPD2019/ccpd_base --labels_dir CCPD2019/ccpd_base/labels --out_dir data/ccpd_plate --max_images 2000 --val_ratio 0.2 --seed 42
"""

import argparse
import os
import shutil
import random
from pathlib import Path


def try_symlink(src, dst):
    """Try to create symlink; fall back to copy if it fails."""
    try:
        os.symlink(src, dst)
        return True
    except (OSError, NotImplementedError):
        shutil.copy2(src, dst)
        return False


def main():
    parser = argparse.ArgumentParser(description="Create YOLO dataset splits with symlinks or copies")
    parser.add_argument("--images_dir", required=True, help="Path to images directory")
    parser.add_argument("--labels_dir", required=True, help="Path to labels directory")
    parser.add_argument("--out_dir", required=True, help="Output directory for splits")
    parser.add_argument("--max_images", type=int, default=2000, help="Maximum images to process")
    parser.add_argument("--val_ratio", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)
    out_dir = Path(args.out_dir)
    
    # Create output directory structure
    train_images_dir = out_dir / "images" / "train"
    val_images_dir = out_dir / "images" / "val"
    train_labels_dir = out_dir / "labels" / "train"
    val_labels_dir = out_dir / "labels" / "val"
    
    train_images_dir.mkdir(parents=True, exist_ok=True)
    val_images_dir.mkdir(parents=True, exist_ok=True)
    train_labels_dir.mkdir(parents=True, exist_ok=True)
    val_labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all image files
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG"}
    all_images = [f for f in images_dir.iterdir() if f.is_file() and f.suffix in image_extensions]
    
    # Limit to max_images
    random.seed(args.seed)
    random.shuffle(all_images)
    all_images = all_images[:args.max_images]
    
    # Filter images that have matching labels
    images_with_labels = []
    for img_path in all_images:
        label_path = labels_dir / (img_path.stem + ".txt")
        if label_path.exists():
            images_with_labels.append((img_path, label_path))
    
    # Split into train/val
    num_val = max(1, int(len(images_with_labels) * args.val_ratio))
    val_pairs = images_with_labels[:num_val]
    train_pairs = images_with_labels[num_val:]
    
    # Process train split
    train_kept = 0
    for img_path, label_path in train_pairs:
        try:
            # Symlink/copy image
            dst_img = train_images_dir / img_path.name
            try_symlink(str(img_path.absolute()), str(dst_img))
            
            # Copy label
            dst_label = train_labels_dir / label_path.name
            shutil.copy2(label_path, dst_label)
            
            train_kept += 1
        except Exception as e:
            print(f"Error processing {img_path.name}: {e}")
    
    # Process val split
    val_kept = 0
    for img_path, label_path in val_pairs:
        try:
            # Symlink/copy image
            dst_img = val_images_dir / img_path.name
            try_symlink(str(img_path.absolute()), str(dst_img))
            
            # Copy label
            dst_label = val_labels_dir / label_path.name
            shutil.copy2(label_path, dst_label)
            
            val_kept += 1
        except Exception as e:
            print(f"Error processing {img_path.name}: {e}")
    
    # Print summary
    print(f"\n=== Dataset Split Summary ===")
    print(f"Total images found: {len(all_images)}")
    print(f"Images with labels: {len(images_with_labels)}")
    print(f"Train samples: {train_kept}")
    print(f"Val samples: {val_kept}")
    print(f"Output directory: {out_dir}")


if __name__ == "__main__":
    main()
