@echo off
title "Boom & Crash 1000 Spike Radar (Phone + Laptop)"
echo ============================================================
echo   Starting Boom 1000 & Crash 1000 Real-Time Spike Radar...
echo   (Alerts Only - Does NOT disturb your Forex Trading Bot)
echo ============================================================
:restart
python -u spike_radar.py
echo.
echo [WARNING] Radar stopped or disconnected. Restarting in 5 seconds...
timeout /t 5
goto restart
