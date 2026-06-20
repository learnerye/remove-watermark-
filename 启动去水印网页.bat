@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PYTHON_EXE=%~dp0backend\venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
    echo Creating Python virtual environment...
    python -m venv backend\venv
    if errorlevel 1 (
        echo.
        echo Failed to create virtual environment. Please install Python and add it to PATH.
        pause
        exit /b 1
    )
)

echo Installing project dependencies...
"%PYTHON_EXE%" -m pip install --upgrade pip
"%PYTHON_EXE%" -m pip install -r backend\requirements.txt
if errorlevel 1 (
    echo.
    echo Failed to install dependencies. Please check Python and network connection.
    pause
    exit /b 1
)

"%PYTHON_EXE%" -c "import simple_lama_inpainting" >nul 2>nul
if errorlevel 1 (
    echo Installing AI inpainting package...
    "%PYTHON_EXE%" -m pip install simple-lama-inpainting --no-deps
    if errorlevel 1 (
        echo.
        echo Failed to install AI inpainting package.
        pause
        exit /b 1
    )
)

echo.
echo Starting AI watermark remover...
start "AI Watermark Service" /D "%~dp0backend" "%PYTHON_EXE%" -m uvicorn main:app --host 0.0.0.0 --port 8000
timeout /t 2 /nobreak >nul
start "" http://127.0.0.1:8000/
