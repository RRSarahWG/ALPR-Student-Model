#!/usr/bin/env python3
"""
Train baseline YOLOv8 model.
Usage: python src/train/train_baseline.py --config configs/student.yaml --data data/ccpd_plate.yaml --device cpu
"""

import argparse
import yaml
from pathlib import Path
from ultralytics import YOLO


def load_config(config_path):
    """Load YAML config."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Train baseline YOLOv8 model")
    parser.add_argument("--config", type=str, required=True, help="Path to model config YAML")
    parser.add_argument("--data", type=str, required=True, help="Path to dataset YAML")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "gpu", "0", "1"], help="Device to use")
    parser.add_argument("--project", type=str, default="runs/detect", help="Project directory")
    parser.add_argument("--name", type=str, default="baseline", help="Run name")
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Load model
    model = YOLO(f"{config['model_name']}.pt")
    
    # Train
    results = model.train(
        data=args.data,
        epochs=config.get("epochs", 25),
        imgsz=config.get("imgsz", 640),
        batch=config.get("batch", 4),
        device=args.device,
        project=args.project,
        name=args.name,
        patience=config.get("patience", 10),
        save=config.get("save", True),
        verbose=config.get("verbose", True)
    )
    
    print(f"\n=== Training Complete ===")
    print(f"Results saved to: {results.save_dir}")


if __name__ == "__main__":
    main()
