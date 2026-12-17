@echo off
rem Runs the whole project and prints a pass/fail summary. Extra arguments are passed on, e.g. run_all.bat --no-llm
cd /d "%~dp0"
python scripts\run_all.py %*
