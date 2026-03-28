"""
CCPD2019 to YOLO Format Converter

Converts CCPD2019 dataset annotations (encoded in filenames) to YOLO format.
Designed for CPU-only systems with minimal memory footprint.

Filename Format: <area>-<tilt>-<bbox>-<corners>-<plate>-<brightness>-<blurriness>.jpg
Bbox Format: x1&y1_x2&y2
YOLO Format: class_id x_center y_center width height (all normalized 0-1)

Example:
025-95_113-154&383_386&473-386&473_154&383-0_0_3_24_33_27_26-124-24.jpg
                      ^^^^^^^^^^^^^^ = bbox extracted
"""

import os
import re
import sys
from pathlib import Path
import cv2
import logging
from typing import Tuple, Optional, List

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_bbox_from_filename(filename: str) -> Optional[Tuple[int, int, int, int]]:
    """
    Extract bounding box coordinates from CCPD filename.
    
    Args:
        filename: Image filename (without path)
    
    Returns:
        Tuple of (x1, y1, x2, y2) or None if parsing fails
    
    Example:
        '025-95_113-154&383_386&473-...' -> (154, 383, 386, 473)
    """
    try:
        # Pattern: -bbox- where bbox is x1&y1_x2&y2
        # Example: -154&383_386&473-
        pattern = r'-(\d+)&(\d+)_(\d+)&(\d+)-'
        match = re.search(pattern, filename)
        
        if match:
            x1, y1, x2, y2 = map(int, match.groups())
            return x1, y1, x2, y2
        else:
            logger.warning(f"Could not parse bbox from: {filename}")
            return None
            
    except Exception as e:
        logger.error(f"Error parsing bbox from {filename}: {e}")
        return None


def get_image_dimensions(image_path: str) -> Optional[Tuple[int, int]]:
    """
    Get image dimensions without loading entire image.
    
    Args:
        image_path: Path to image file
    
    Returns:
        Tuple of (width, height) or None if error
    """
    try:
        img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            logger.error(f"Could not read image: {image_path}")
            return None
        height, width = img.shape[:2]
        return width, height
    except Exception as e:
        logger.error(f"Error reading image {image_path}: {e}")
        return None


def bbox_to_yolo_format(
    x1: int, 
    y1: int, 
    x2: int, 
    y2: int, 
    img_width: int, 
    img_height: int
) -> Tuple[float, float, float, float]:
    """
    Convert pixel coordinates to YOLO normalized format.
    
    Args:
        x1, y1, x2, y2: Pixel coordinates (top-left and bottom-right)
        img_width: Image width in pixels
        img_height: Image height in pixels
    
    Returns:
        Tuple of (x_center, y_center, width, height) - all normalized to [0, 1]
    """
    x_center = ((x1 + x2) / 2.0) / img_width
    y_center = ((y1 + y2) / 2.0) / img_height
    width = (x2 - x1) / img_width
    height = (y2 - y1) / img_height
    
    # Clamp values to [0, 1] (safety for edge cases)
    x_center = max(0, min(1, x_center))
    y_center = max(0, min(1, y_center))
    width = max(0, min(1, width))
    height = max(0, min(1, height))
    
    return x_center, y_center, width, height


def create_yolo_label(bbox_coords: Tuple[float, float, float, float], class_id: int = 0) -> str:
    """
    Create YOLO format annotation line.
    
    Args:
        bbox_coords: Tuple of (x_center, y_center, width, height)
        class_id: Class ID (default 0 for license plate)
    
    Returns:
        YOLO format string
    """
    x_center, y_center, width, height = bbox_coords
    return f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"


def process_single_image(
    image_path: str, 
    labels_dir: str,
    class_id: int = 0
) -> bool:
    """
    Process single image and save YOLO format label.
    
    Args:
        image_path: Full path to image file
        labels_dir: Directory to save labels
        class_id: Class ID for YOLO format
    
    Returns:
        True if successful, False otherwise
    """
    try:
        filename = os.path.basename(image_path)
        
        # Extract bbox from filename
        bbox = parse_bbox_from_filename(filename)
        if bbox is None:
            return False
        
        x1, y1, x2, y2 = bbox
        
        # Get image dimensions
        dims = get_image_dimensions(image_path)
        if dims is None:
            return False
        
        img_width, img_height = dims
        
        # Validate bbox coordinates
        if not (0 <= x1 < x2 <= img_width and 0 <= y1 < y2 <= img_height):
            logger.warning(f"Invalid bbox for {filename}: bbox=({x1},{y1},{x2},{y2}), img=({img_width}x{img_height})")
            return False
        
        # Convert to YOLO format
        yolo_coords = bbox_to_yolo_format(x1, y1, x2, y2, img_width, img_height)
        yolo_line = create_yolo_label(yolo_coords, class_id)
        
        # Create label filename (same name, .txt extension)
        label_name = os.path.splitext(filename)[0] + '.txt'
        label_path = os.path.join(labels_dir, label_name)
        
        # Save label
        with open(label_path, 'w') as f:
            f.write(yolo_line + '\n')
        
        logger.info(f"✓ {filename}")
        return True
        
    except Exception as e:
        logger.error(f"Error processing {image_path}: {e}")
        return False


def process_folder(
    folder_path: str, 
    output_dir: str = None,
    max_images: Optional[int] = None
) -> None:
    """
    Process all images in a CCPD folder.
    
    Args:
        folder_path: Path to CCPD folder (e.g., 'ccpd_base')
        output_dir: Output directory for labels (default: folder/labels)
        max_images: Maximum images to process (good for testing)
    """
    folder_path = Path(folder_path)
    
    if not folder_path.exists():
        logger.error(f"Folder not found: {folder_path}")
        return
    
    # Create labels directory
    if output_dir is None:
        output_dir = folder_path / 'labels'
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Labels will be saved to: {output_dir}")
    
    # Find all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    image_files = [
        f for f in folder_path.iterdir() 
        if f.is_file() and f.suffix.lower() in image_extensions
    ]
    
    if not image_files:
        logger.warning(f"No images found in {folder_path}")
        return
    
    # Limit if testing
    if max_images:
        image_files = image_files[:max_images]
    
    logger.info(f"Found {len(image_files)} images to process")
    logger.info("=" * 60)
    
    # Process images
    successful = 0
    failed = 0
    
    for i, image_path in enumerate(image_files, 1):
        if process_single_image(str(image_path), str(output_dir)):
            successful += 1
        else:
            failed += 1
        
        # Progress indicator
        if i % 100 == 0:
            logger.info(f"Progress: {i}/{len(image_files)} images processed")
    
    logger.info("=" * 60)
    logger.info(f"Processing complete!")
    logger.info(f"Successful: {successful}, Failed: {failed}")
    logger.info(f"Labels saved to: {output_dir}")


def validate_labels(labels_dir: str, sample_size: int = 5) -> None:
    """
    Validate generated labels by checking format and ranges.
    
    Args:
        labels_dir: Directory containing label files
        sample_size: Number of labels to sample check
    """
    labels_dir = Path(labels_dir)
    label_files = list(labels_dir.glob('*.txt'))
    
    if not label_files:
        logger.warning("No label files found to validate")
        return
    
    logger.info(f"Validating {len(label_files)} label files (sampling {sample_size})...")
    
    import random
    sample = random.sample(label_files, min(sample_size, len(label_files)))
    
    valid_count = 0
    for label_file in sample:
        try:
            with open(label_file, 'r') as f:
                line = f.read().strip()
            
            parts = line.split()
            if len(parts) != 5:
                logger.warning(f"Invalid format in {label_file.name}: expected 5 fields, got {len(parts)}")
                continue
            
            class_id = int(parts[0])
            coords = list(map(float, parts[1:]))
            
            # Check ranges
            if not (0 <= class_id <= 80):
                logger.warning(f"{label_file.name}: class_id out of range")
                continue
            
            if not all(0 <= c <= 1 for c in coords):
                logger.warning(f"{label_file.name}: coordinates out of [0,1] range")
                continue
            
            valid_count += 1
            logger.info(f"✓ {label_file.name}: class={class_id}, x_c={coords[0]:.3f}, y_c={coords[1]:.3f}")
            
        except Exception as e:
            logger.error(f"Error validating {label_file.name}: {e}")
    
    logger.info(f"Validation complete: {valid_count}/{len(sample)} samples valid")


def main():
    """Main entry point with CLI interface."""
    
    print("\n" + "=" * 60)
    print("CCPD2019 to YOLO Format Converter")  
    print("=" * 60)
    
    # Get input folder
    if len(sys.argv) > 1:
        folder_path = sys.argv[1]
    else:
        folder_path = input("\nEnter path to CCPD folder (e.g., 'ccpd_base'): ").strip()
    
    if not folder_path:
        logger.error("No folder specified")
        return
    
    # Ask about max images for testing
    max_images = None
    test_mode = input("Process all images? (y/n, default=y): ").strip().lower()
    if test_mode == 'n':
        try:
            max_images = int(input("Enter number of images to test with: "))
        except ValueError:
            logger.warning("Invalid number, processing all images")
    
    print()
    
    # Process
    process_folder(folder_path, max_images=max_images)
    
    # Validate
    validate_choice = input("\nValidate generated labels? (y/n, default=y): ").strip().lower()
    if validate_choice != 'n':
        labels_dir = Path(folder_path) / 'labels'
        if labels_dir.exists():
            validate_labels(str(labels_dir))
    
    print("\n✓ Done!\n")


if __name__ == "__main__":
    main()
