#!/bin/bash

echo "Starting Traffic Sign Recognition System..."
echo

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Run the application
echo
echo "Starting Streamlit application..."
echo "Application will be available at: http://localhost:8501"
echo
streamlit run app/working_app.py --server.port=8501 --server.headless=false
