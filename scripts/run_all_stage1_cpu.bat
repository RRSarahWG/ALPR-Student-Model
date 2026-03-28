@echo off
REM Stage 1: Data preparation, training, inference, cropping, and benchmarking on CPU

echo ================================
echo CCPD License Plate Detection Pipeline (CPU)
echo ================================

REM 1. Create splits
echo.
echo [1/5] Creating train/val splits...
python scripts/make_splits.py --images_dir CCPD2019/ccpd_base --labels_dir CCPD2019/ccpd_base/labels --out_dir data/ccpd_plate --max_images 2000 --val_ratio 0.2 --seed 42
if %ERRORLEVEL% neq 0 (
    echo Error in make_splits.py
    exit /b 1
)

REM 2. Train baseline model
echo.
echo [2/5] Training baseline model...
python train_cpu.py --data data/ccpd_plate.yaml --weights yolov8n.pt --epochs 25 --imgsz 640 --batch 4
if %ERRORLEVEL% neq 0 (
    echo Error in train_cpu.py
    exit /b 1
)

REM 3. Run inference
echo.
echo [3/5] Running inference on validation set...
python infer_cpu.py --weights runs/detect/train/weights/best.pt --source data/ccpd_plate/images/val --out_dir runs/preds --conf 0.25 --imgsz 640
if %ERRORLEVEL% neq 0 (
    echo Error in infer_cpu.py
    exit /b 1
)

REM 4. Crop detected plates
echo.
echo [4/5] Cropping detected license plates...
python crop_plates.py --preds runs/preds/preds.json --images_dir data/ccpd_plate/images/val --out_dir runs/crops --min_conf 0.25
if %ERRORLEVEL% neq 0 (
    echo Error in crop_plates.py
    exit /b 1
)

REM 5. Benchmark inference
echo.
echo [5/5] Benchmarking inference speed...
python bench_cpu.py --weights runs/detect/train/weights/best.pt --source data/ccpd_plate/images/val --imgsz 640 --conf 0.25 --warmup 5
if %ERRORLEVEL% neq 0 (
    echo Error in bench_cpu.py
    exit /b 1
)

echo.
echo ================================
echo Pipeline completed successfully!
echo ================================
echo.
echo Results:
echo   Training: runs/detect/train/
echo   Inference: runs/preds/
echo   Crops: runs/crops/
echo.
pause
