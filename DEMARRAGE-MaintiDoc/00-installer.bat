@echo off
setlocal
cd /d "%~dp0.."

echo [1/4] Creation de l'environnement Python...
python -m venv .venv
if errorlevel 1 (
  echo ERREUR: Python 3.11 ou plus recent est requis.
  pause
  exit /b 1
)

echo [2/4] Installation des dependances backend...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo ERREUR: installation backend impossible.
  pause
  exit /b 1
)

echo [3/4] Preparation de l'OCR francais...
".venv\Scripts\python.exe" -m backend.setup_ocr

echo [4/4] Installation des dependances React...
cd /d "%~dp0..\frontend"
npm install
if errorlevel 1 (
  echo ERREUR: installation frontend impossible.
  pause
  exit /b 1
)

echo.
echo Installation terminee.
echo Executez ensuite 01-démarrer-tout.bat.
pause
