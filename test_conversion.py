#!/usr/bin/env python
"""Test script for CCPD to YOLO conversion"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from ccpd_to_yolo import process_folder, validate_labels
from pathlib import Path

# Test with ccpd_base
folder = Path("CCPD2019/ccpd_base")
if folder.exists():
    print(f"Processing {folder}...")
    process_folder(str(folder), max_images=10)
    
    labels_dir = folder / 'labels'
    if labels_dir.exists():
        print("\nValidating generated labels...")
        validate_labels(str(labels_dir), sample_size=5)
else:
    print(f"Error: {folder} not found")
    print(f"Current directory: {os.getcwd()}")
    print(f"Contents: {os.listdir('.')}")
