$env:DEBUG_TRACE = "1"

$env:PYTHONPATH = "src"

# Start FastAPI backend in a new PowerShell window
Start-Process powershell -ArgumentList "-NoExit", "-Command", "`$env:PYTHONPATH='src'; .\.venv\Scripts\python.exe -m uvicorn app.api:app --reload --reload-dir src --port 8000"
# Start Streamlit frontend in a new PowerShell window
Start-Process powershell -ArgumentList "-NoExit", "-Command", "`$env:PYTHONPATH='src'; .\.venv\Scripts\python.exe -m streamlit run src/app/ui.py --server.headless true"

# Open the UI in your browser
Start-Sleep -Seconds 2
Start-Process "http://localhost:8501"
