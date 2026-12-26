@echo off
setlocal
cd /d "%~dp0.."
echo Demarrage du backend sur http://127.0.0.1:8001
"%~dp0..\.venv\Scripts\python.exe" -m uvicorn backend.app:app --host 127.0.0.1 --port 8001
