"""
Dosya / video giriş-çıkış yardımcıları.

Windows'ta OpenCV, Türkçe karakter (ç, ğ, ı, ö, ş, ü) içeren yollarda video açma ve resim
yazmada sorun çıkarabiliyor. Buradaki fonksiyonlar bu durumlara karşı güvenli alternatifler sunar.
"""
import hashlib
import os
import shutil
import tempfile

import cv2
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TMP_DIR = os.path.join(PROJECT_DIR, "cache", "_ascii")


def _is_ascii(s):
    try:
        s.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def _ascii_alias(path):
    """ASCII olmayan bir yol için cache/_ascii altında (bir kez) bir kopya oluşturur."""
    os.makedirs(_TMP_DIR, exist_ok=True)
    st = os.stat(path)
    key = hashlib.md5(f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}".encode("utf-8")).hexdigest()[:16]
    alias = os.path.join(_TMP_DIR, key + os.path.splitext(path)[1].lower())
    if not os.path.exists(alias):
        try:
            os.link(path, alias)
        except OSError:
            shutil.copyfile(path, alias)
    return alias


def open_video(path):
    """cv2.VideoCapture; Türkçe karakterli yolda açılamazsa ASCII kopya üzerinden açar."""
    cap = cv2.VideoCapture(path)
    if cap.isOpened():
        return cap
    cap.release()
    if os.path.exists(path):
        rel = os.path.relpath(path)
        if _is_ascii(rel) and rel != path:
            cap = cv2.VideoCapture(rel)
            if cap.isOpened():
                return cap
            cap.release()
        if not _is_ascii(os.path.abspath(path)):
            cap = cv2.VideoCapture(_ascii_alias(path))
            if cap.isOpened():
                return cap
    return cv2.VideoCapture(path)  # açılmamış nesne (isOpened() False)


def imwrite(path, img, params=None):
    """Unicode yollarda da çalışan cv2.imwrite karşılığı."""
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img, params or [])
    if not ok:
        return False
    with open(path, "wb") as fh:
        fh.write(buf.tobytes())
    return True


def atomic_save_npz(path, **arrays):
    """Önbelleği yarım yazılmış dosya bırakmadan kaydeder (geçici dosya + os.replace)."""
    d = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(suffix=".npz", dir=d)
    os.close(fd)
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def atomic_write_text(path, text):
    d = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
