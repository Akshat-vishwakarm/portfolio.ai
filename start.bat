@echo off
setlocal EnableExtensions

cd /d "%~dp0"

echo ==================================================
echo   Akshat AI - RAG Portfolio Chatbot Launcher
echo ==================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment not found at .venv\Scripts\python.exe
    echo Run: python -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

if not exist "frontend\node_modules" (
    echo [INFO] Installing frontend dependencies...
    pushd frontend
    call npm install
    if errorlevel 1 (
        popd
        echo [ERROR] Frontend npm install failed.
        pause
        exit /b 1
    )
    popd
)

if not exist ".env" (
    echo [WARN] Root .env file not found. Copying .env.example to .env...
    copy ".env.example" ".env" >nul
    echo [WARN] Remember to add your GEMINI_API_KEY in .env!
)

echo [1/3] Checking backend port 8000...
netstat -ano | findstr ":8000 " | findstr "LISTENING" >nul
if %errorlevel%==0 (
    echo [INFO] Port 8000 is already listening. Skipping duplicate backend launch.
) else (
    echo [1/3] Starting FastAPI backend on http://localhost:8000 ...
    start "Akshat AI Backend" cmd /k "cd /d "%~dp0" && call .venv\Scripts\activate.bat && uvicorn backend.main:app --host 127.0.0.1 --port 8000"
)

echo [2/3] Checking frontend port 3000...
netstat -ano | findstr ":3000 " | findstr "LISTENING" >nul
if %errorlevel%==0 (
    echo [INFO] Port 3000 is already listening. Skipping duplicate frontend launch.
) else (
    echo [2/3] Starting Next.js frontend on http://localhost:3000 ...
    start "Akshat AI Frontend" cmd /k "cd /d "%~dp0frontend" && npm run dev -- --port 3000"
)

echo [3/3] Waiting briefly for servers to initialize...
timeout /t 4 /nobreak >nul
start "" "http://localhost:3000"

echo.
echo Akshat AI is launching:
echo   - Chatbot UI:   http://localhost:3000
echo   - Backend API:  http://localhost:8000
echo   - API Docs:     http://localhost:8000/docs
echo.
endlocal
