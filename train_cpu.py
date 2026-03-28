#!/usr/bin/env python3
"""
Train YOLOv8n on CPU for license plate detection.
Usage: python train_cpu.py --data data/ccpd_plate.yaml --weights yolov8n.pt --epochs 25 --imgsz 640 --batch 4
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8n on CPU")
    parser.add_argument("--data", type=str, default="data/ccpd_plate.yaml", help="Path to dataset YAML")
    parser.add_argument("--weights", type=str, default="yolov8n.pt", help="Pretrained weights")
    parser.add_argument("--epochs", type=int, default=25, help="Number of epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=4, help="Batch size")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint")
    parser.add_argument("--project", type=str, default="runs/detect", help="Project directory")
    parser.add_argument("--name", type=str, default="train", help="Run name")
    
    args = parser.parse_args()
    # Load model
    model = YOLO(args.weights)
    
    # Train
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device="cpu",
        project=args.project,
        name=args.name,
        resume=args.resume,
        patience=10,
        save=True,
        verbose=True
    )
    
    # Print metrics
    print("\n=== Training Complete ===")
    print(f"mAP50: {results.box.map50:.4f}")
    print(f"mAP50-95: {results.box.map:.4f}")
    print(f"Precision: {results.box.p.mean():.4f}")
    print(f"Recall: {results.box.r.mean():.4f}")
    print(f"Results saved to: {results.save_dir}")


if __name__ == "__main__":
    main()
