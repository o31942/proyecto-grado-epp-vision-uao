@echo off
cd /d "%~dp0"
echo Iniciando Tablero Interactivo EPP Vision (Streamlit)...
".venv\Scripts\python.exe" -m streamlit run src\epp_vision\app\dashboard.py
pause
