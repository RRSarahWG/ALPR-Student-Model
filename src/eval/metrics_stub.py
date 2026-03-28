"""
Evaluation metrics and utilities (stub for future implementation).
"""

import json
from pathlib import Path


def load_predictions(preds_json):
    """Load predictions from JSON."""
    with open(preds_json, "r") as f:
        return json.load(f)


def compute_map(predictions, ground_truth):
    """
    Compute mAP (stub).
    TODO: Implement mAP calculation.
    """
    print("TODO: Implement mAP calculation")
    return None


def compute_precision(predictions, ground_truth):
    """
    Compute precision (stub).
    TODO: Implement precision calculation.
    """
    print("TODO: Implement precision calculation")
    return None


def compute_recall(predictions, ground_truth):
    """
    Compute recall (stub).
    TODO: Implement recall calculation.
    """
    print("TODO: Implement recall calculation")
    return None


def iou_2d(box1, box2):
    """
    Compute IoU between two boxes.
    box = [x1, y1, x2, y2]
    """
    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])
    
    if x2_inter <= x1_inter or y2_inter <= y1_inter:
        return 0.0
    
    inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
    
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0
