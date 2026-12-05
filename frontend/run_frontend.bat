@echo off
title Samarth's AI Workbench Frontend
cd /d "%~dp0\.."
echo Starting Samarth's AI Workbench Web UI...
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" run_frontend.py
) else (
    python run_frontend.py
)
pause
