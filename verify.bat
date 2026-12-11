@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
python -m unittest discover -s experiment\tests
if errorlevel 1 exit /b 1
python -m unittest discover -s strong_experiment\tests
if errorlevel 1 exit /b 1
python experiment\analyze_review_round3.py
exit /b %errorlevel%
