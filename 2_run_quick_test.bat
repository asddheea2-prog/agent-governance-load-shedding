@echo off
cd /d "%~dp0"
echo Quick test with the MOCK agent (about 5-10 minutes). Results are NOT for the paper.
python run_experiments.py --agent mock --n-scen 400 --n-ood 90 --seeds 0 1 2 --fast
echo.
echo Tables are in the folder results\mock
pause
