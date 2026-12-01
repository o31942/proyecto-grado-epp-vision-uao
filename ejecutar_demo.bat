@echo off
cd /d "%~dp0"
echo Ejecutando verificacion integral OE1 -> OE2 -> OE3...
".venv\Scripts\python.exe" scripts\run_full_demo.py
echo.
echo Listo! Revisa los informes en reports\generated\demo_run\
pause
