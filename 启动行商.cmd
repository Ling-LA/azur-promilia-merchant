@echo off
chcp 65001 >nul
cd /d "%~dp0"
python merchant_ui.py
pause
