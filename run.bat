@echo off
title Malaysia Weather AI - Local Server
echo.
echo  ============================================
echo   Malaysia Tourist Spot Weather AI
echo   Starting local server on http://localhost:8501
echo  ============================================
echo.
"D:\Anaconda\python.exe" -m streamlit run "%~dp0app.py" --server.port 8501 --server.address localhost
pause
