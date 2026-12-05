#!/bin/bash
# HareketKoçu - macOS / Linux için tek tıkla kurulum + başlatma
cd "$(dirname "$0")" || exit 1
PY=python3
if ! command -v $PY >/dev/null 2>&1; then
  echo "Python 3 bulunamadı. https://www.python.org/downloads/ adresinden Python 3.10+ kurun."
  read -r -p "Kapatmak için Enter'a basın..."; exit 1
fi
if [ ! -d ".venv" ]; then
  echo "Sanal ortam oluşturuluyor (.venv)..."
  $PY -m venv .venv || { echo "Sanal ortam oluşturulamadı."; read -r -p "Enter..."; exit 1; }
fi
# shellcheck disable=SC1091
source .venv/bin/activate
if ! python -c "import flask, ultralytics, cv2, imageio_ffmpeg" >/dev/null 2>&1; then
  echo "Gerekli paketler kuruluyor, ilk seferde birkaç dakika sürebilir..."
  python -m pip install --upgrade pip >/dev/null
  if [ "$(uname)" = "Linux" ]; then
    # Linux'ta varsayılan PyTorch birkaç GB'lık CUDA paketleriyle gelir; CPU sürümü yeterlidir
    python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  fi
  python -m pip install -r requirements.txt || { echo "Paket kurulumu başarısız."; read -r -p "Enter..."; exit 1; }
fi
if ! python -c "import mediapipe" >/dev/null 2>&1; then
  echo "MediaPipe kuruluyor (poz modeli)..."
  python -m pip install "mediapipe>=0.10.14" || echo "MediaPipe kurulamadı, YOLOv8-Pose ile devam ediliyor."
fi
if [ ! -f "moves/set-shot/reference.mp4" ]; then
  echo "Örnek hareket videoları indiriliyor..."
  python tools/fetch_moves.py
fi
python app.py
