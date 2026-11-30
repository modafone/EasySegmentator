@echo off
rem EasySegmentator setup: creates .venv and installs the dependencies.
rem ASCII only on purpose (cmd.exe code page).
setlocal
cd /d "%~dp0"

set PYVER=
py -3.13 -c "import sys" >nul 2>nul && set PYVER=3.13
if not defined PYVER py -3.12 -c "import sys" >nul 2>nul && set PYVER=3.12
if not defined PYVER (
    echo Python 3.13 or 3.12, 64-bit, was not found.
    echo Install it from https://www.python.org/downloads/ and run setup.bat again.
    pause
    exit /b 1
)
echo Using Python %PYVER%

if not exist ".venv\Scripts\python.exe" py -%PYVER% -m venv .venv
if not exist ".venv\Scripts\python.exe" (
    echo Could not create the virtual environment .venv
    pause
    exit /b 1
)

set DEFAULT=1
where nvidia-smi >nul 2>nul && set DEFAULT=2
echo.
echo Select the PyTorch build:
echo   1 = CPU only
echo   2 = NVIDIA GPU, CUDA 12.6
set CHOICE=%DEFAULT%
set /p CHOICE=Enter 1 or 2 [%DEFAULT%]: 
set TORCH_INDEX=https://download.pytorch.org/whl/cpu
if "%CHOICE%"=="2" set TORCH_INDEX=https://download.pytorch.org/whl/cu126

".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install torch torchvision --index-url %TORCH_INDEX%
if errorlevel 1 (
    echo PyTorch installation failed.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Installation of the requirements failed.
    pause
    exit /b 1
)
echo.
echo Setup finished. Start the application with run.bat
pause
