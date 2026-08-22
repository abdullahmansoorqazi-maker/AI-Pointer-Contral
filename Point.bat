@echo off
title Sara AI Assistant
echo =====================================
echo        Pointer...
echo =====================================
cd /d "C:\Users\Dell\OneDrive\Desktop\My Projects\AI Pointer cdontral"
py -3.12 Pointer.py
if errorlevel 1 (
    echo.
    echo Pointer failed to start.
    pause
)
