@echo off
cd /d "%~dp0"
echo Starting Web Watermark Remover server...
start "" ".venv\Scripts\python.exe" web_app.py
timeout /t 3 >nul
start "" "http://localhost:5000"
