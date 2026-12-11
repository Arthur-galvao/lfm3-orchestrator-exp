@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-lfm3-orchestrator.ps1" -Model "%~dp0outputs\export_eggroll_v6\eggroll_v6_gen5_q8_0.gguf" %*
