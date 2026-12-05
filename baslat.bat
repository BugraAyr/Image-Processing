@echo off
chcp 65001 >nul
cd /d "%~dp0"
title HareketKocu
where python >nul 2>nul
if errorlevel 1 (
  echo Python bulunamadi. https://www.python.org/downloads/ adresinden Python 3.10 veya 3.11 kurun
  echo ve kurulumda "Add Python to PATH" kutusunu isaretleyin.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Sanal ortam olusturuluyor ^(.venv^)...
  python -m venv .venv
  if errorlevel 1 (
    echo Sanal ortam olusturulamadi.
    pause
    exit /b 1
  )
)
call ".venv\Scripts\activate.bat"
python -c "import flask, ultralytics, cv2, imageio_ffmpeg" >nul 2>nul
if errorlevel 1 (
  echo Gerekli paketler kuruluyor, bu ilk seferde birkac dakika surebilir...
  python -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Paket kurulumu basarisiz oldu. Internet baglantinizi kontrol edin.
    pause
    exit /b 1
  )
)
python -c "import mediapipe" >nul 2>nul
if errorlevel 1 (
  echo MediaPipe kuruluyor ^(poz modeli^)...
  python -m pip install "mediapipe>=0.10.14"
  if errorlevel 1 echo MediaPipe kurulamadi, YOLOv8-Pose ile devam ediliyor.
)
if not exist "moves\set-shot\reference.mp4" (
  echo Ornek hareket videolari indiriliyor...
  python tools\fetch_moves.py
)
python app.py
pause
