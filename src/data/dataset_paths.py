"""
Centralized dataset paths for CCPD license plate detection.
"""

from pathlib import Path


class DatasetPaths:
    """Manage all dataset paths."""
    
    # Raw data directories
    CCPD_BASE = Path("CCPD2019/ccpd_base")
    CCPD_BLUR = Path("CCPD2019/ccpd_blur")
    CCPD_CHALLENGE = Path("CCPD2019/ccpd_challenge")
    CCPD_DB = Path("CCPD2019/ccpd_db")
    CCPD_FN = Path("CCPD2019/ccpd_fn")
    CCPD_NP = Path("CCPD2019/ccpd_np")
    CCPD_ROTATE = Path("CCPD2019/ccpd_rotate")
    CCPD_TILT = Path("CCPD2019/ccpd_tilt")
    CCPD_WEATHER = Path("CCPD2019/ccpd_weather")
    
    # Splits
    DATA_ROOT = Path("data")
    CCPD_PLATE = DATA_ROOT / "ccpd_plate"
    CCPD_PLATE_IMAGES = CCPD_PLATE / "images"
    CCPD_PLATE_LABELS = CCPD_PLATE / "labels"
    
    # Config
    CONFIG_ROOT = Path("configs")
    STUDENT_CONFIG = CONFIG_ROOT / "student.yaml"
    TEACHER_CONFIG = CONFIG_ROOT / "teacher.yaml"
    CCPD_YAML = DATA_ROOT / "ccpd_plate.yaml"
    
    # Output directories
    RUNS_ROOT = Path("runs")
    RUNS_DETECT = RUNS_ROOT / "detect"
    RUNS_PREDS = RUNS_ROOT / "preds"
    RUNS_CROPS = RUNS_ROOT / "crops"
    
    @staticmethod
    def ensure_dirs():
        """Create required directories."""
        DatasetPaths.DATA_ROOT.mkdir(parents=True, exist_ok=True)
        DatasetPaths.CCPD_PLATE.mkdir(parents=True, exist_ok=True)
        DatasetPaths.CCPD_PLATE_IMAGES.mkdir(parents=True, exist_ok=True)
        DatasetPaths.CCPD_PLATE_LABELS.mkdir(parents=True, exist_ok=True)
        DatasetPaths.RUNS_ROOT.mkdir(parents=True, exist_ok=True)
        DatasetPaths.CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
