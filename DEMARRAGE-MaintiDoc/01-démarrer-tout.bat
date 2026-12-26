@echo off
setlocal
cd /d "%~dp0.."
set "SCRIPT_DIR=%~dp0"

echo Verification d'Ollama...
ollama list
if errorlevel 1 (
  echo Ollama n'est pas accessible. Demarrez Ollama puis relancez ce script.
  pause
  exit /b 1
)

echo Demarrage du backend MaintiDoc sur http://127.0.0.1:8001 ...
start "MaintiDoc - Backend" cmd.exe /k ""%SCRIPT_DIR%02-démarrer-backend.bat""

echo Demarrage du frontend React sur http://127.0.0.1:5173 ...
start "MaintiDoc - Frontend" cmd.exe /k ""%SCRIPT_DIR%03-démarrer-frontend.bat""

echo Attente des serveurs...
timeout /t 12 /nobreak >nul
start "" "http://127.0.0.1:5173"
echo Interface ouverte dans le navigateur.
