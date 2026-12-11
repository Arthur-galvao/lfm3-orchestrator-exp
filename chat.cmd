@echo off
set PYTHONUTF8=1
"%~dp0.venv-rocm\Scripts\python.exe" "%~dp0scripts\chat_tui.py" %*
