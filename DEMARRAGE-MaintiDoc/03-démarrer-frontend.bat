@echo off
setlocal
cd /d "%~dp0..\frontend"
echo Demarrage du frontend sur http://127.0.0.1:5173
npm run dev -- --host 127.0.0.1
