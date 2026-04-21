@echo off
title GridSense Edge - Smart Grid Stability Monitor
:: Ensure the script runs in its own directory to prevent path errors
cd /d "%~dp0"

echo ============================================================
echo   GRIDSENSE EDGE - SMART GRID STABILITY MONITOR
echo ============================================================
echo.

echo [1/3] Checking dependencies...
pip install -q -r requirements.txt
if %errorlevel% neq 0 (
    echo [FAILED] Could not install dependencies. 
    echo Please make sure Python is installed and added to your PATH.
    pause
    exit /b 1
)
echo [OK] Dependencies ready.
echo.

:: Check if the model has already been trained
if not exist "results\model.joblib" (
    echo [2/3] First time setup: Training Machine Learning Model...
    python train_model.py
    if %errorlevel% neq 0 (
        echo [FAILED] Model training failed.
        pause
        exit /b 1
    )
    echo [OK] Model trained.
    echo.
) else (
    echo [2/3] Machine Learning model found. Skipping training.
    echo.
)

echo [3/3] Starting Edge Simulator Streaming Server...
echo.
echo ============================================================
echo   Your browser will open the dashboard automatically.
echo   Keep this black window open to keep the simulation alive!
echo   Close this window or press Ctrl+C to stop.
echo ============================================================
echo.

:: Open the web browser pointing to the local dashboard
timeout /t 2 /nobreak >nul
start http://localhost:8080/

:: Start the Python Edge Simulator stream and hold the terminal open
python edge_simulator.py --serve

pause