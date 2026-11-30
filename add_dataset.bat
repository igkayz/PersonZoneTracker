@echo off
chcp 65001 >nul
title Добавление датасета (YOLO + SQLite v6)
cd /d "%~dp0"

set "PY_CMD=python"
if exist ".venv\Scripts\python.exe" set "PY_CMD=.venv\Scripts\python.exe"

"%PY_CMD%" add_dataset.py
pause
