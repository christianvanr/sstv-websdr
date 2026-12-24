@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo De Python-omgeving .venv ontbreekt. Zie README.md, onder Installeren.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" "packet_decoder.py" %*
