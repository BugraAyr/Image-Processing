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
if not exist "moves\set-shot\reference.mp4" (
  echo Ornek hareket videolari indiriliyor...
  python tools\fetch_moves.py
)
python app.py
pause
