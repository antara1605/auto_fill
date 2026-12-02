@echo off
setlocal
set ROOT=%~dp0

start "AutoFill Backend" cmd /k "cd /d "%ROOT%backend" && python -m uvicorn app.main:app --host 127.0.0.1 --port 8000"
start "AutoFill Frontend" cmd /k "cd /d "%ROOT%frontend" && npm run dev"

echo AutoFill backend (http://127.0.0.1:8000) and frontend (http://localhost:5173) started.
