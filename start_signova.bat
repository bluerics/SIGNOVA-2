@echo off
title SIGNOVA - ASL to English & Ilocano Speech Translator
cd /d "%~dp0"
echo Starting SIGNOVA Trained Keras AI Server (port 8010)...
start "SIGNOVA Keras AI Server" cmd /k "python -m uvicorn backend.signova_server:app --host 127.0.0.1 --port 8010"
timeout /t 3 /nobreak >nul
echo Starting SIGNOVA Vue 3 Touchscreen GUI (http://localhost:5173)...
start "SIGNOVA Frontend GUI" cmd /k "npm run dev"
timeout /t 3 /nobreak >nul
start "" "http://localhost:5173/"
echo SIGNOVA is launching! Open http://localhost:5173/ if your browser did not open automatically.
