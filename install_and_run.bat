@echo off
echo ==============================================
echo Installing requirements and starting Web App...
echo ==============================================

if not exist ".venv" (
    echo Creating virtual environment...
    python -m venv .venv
)

echo Activating virtual environment...
call .venv\Scripts\activate.bat

echo Installing dependencies (this might take a minute)...
pip install -r requirements.txt

echo.
echo Starting the Web App...
start "" ".venv\Scripts\python.exe" web_app.py

timeout /t 3 >nul
start "" "http://localhost:5000"
