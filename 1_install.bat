@echo off
cd /d "%~dp0"
echo Installing the required libraries...
python -m pip install -r requirements.txt
echo.
echo Done. Now double-click 2_run_quick_test.bat
pause
