@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Python environment missing. See README.md for installation.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app/cnn_demo.py --server.address 127.0.0.1 --browser.serverAddress 127.0.0.1 --browser.gatherUsageStats false
if errorlevel 1 pause
