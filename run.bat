@echo off
rem Starts EasySegmentator. Image / DICOM files or folders dropped on this file are opened.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m easysegmentator %*
if errorlevel 1 pause
