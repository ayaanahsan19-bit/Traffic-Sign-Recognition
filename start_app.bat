@echo off
echo Starting Traffic Sign Recognition System...
echo.

REM Check if virtual environment exists
if not exist "venv\Scripts\activate.bat" (
    echo Creating virtual environment...
    python -m venv venv
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Install dependencies
echo Installing dependencies...
pip install -r requirements.txt

REM Run the application
echo.
echo Starting Streamlit application...
echo Application will be available at: http://localhost:8501
echo.
streamlit run app/working_app.py --server.port=8501 --server.headless=false

pause
