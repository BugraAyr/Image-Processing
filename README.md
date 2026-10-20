# AI Spor & Hareket Koçluğu (Pose Feedback System)

Bu proje, bilgisayarla görme ve yapay zeka duruş kestirimi (**YOLOv8-Pose / Deep Learning**) kullanarak kullanıcının video veya kamera karşısında yaptığı egzersizleri analiz eden, hatalı duruşları gerçek zamanlı tespit edip **görsel (HUD) ve sesli Türkçe geri bildirim** veren bir koçluk sistemidir.

Yoga, fitness, basketbol ve futbol gibi farklı branşlara uygun modüler bir mimariye sahiptir.

---

## 🚀 Özellikler

- **Gerçek Zamanlı İskelet & Eklem Tespiti:** Omuz, dirsek, kalça, diz ve bilek koordinatlarını yüksek FPS ile çıkarır.
- **Dinamik Eklem Açısı Hesaplama:** Vektörel trigonometri ile 3 nokta arasındaki açıları anlık hesaplar.
- **Akıllı Form Skoru (0 - %100):** Duruşun doğruluğunu renklendirerek kullanıcıya anlık puan verir.
- **Sesli Türkçe Koçluk (TTS):** Hatalı bir açı yapıldığında (örneğin *"Ön dizini 90 dereceye kadar bük"* veya *"Sol kolunu omuz hizasına kaldır"*) sesli olarak uyarır. Donma yapmaması için asenkron (thread) çalışır.
- **Eğitmen Videosu ile Yan Yana (Split-Screen) Modu:** Sol tarafta eğitmen videosunu oynatırken sağ tarafta kullanıcının kamerasını eş zamanlı analiz eder.
- **Modüler Kural Sistemi:** `config/exercises.py` dosyasına yalnızca birkaç satır ekleyerek yeni sporlar (örneğin tenis, boks, pilates) ekleyebilirsiniz.

---

## 📂 Proje Yapısı

```
image/
│── coach.py                   # Koçluk yöneticisi (Tüm modülleri birleştiren sınıf)
│── main.py                    # Ana uygulama çalıştırma scripti
│── requirements.txt           # Gerekli Python kütüphaneleri
│── README.md                  # Proje kılavuzu
│
├── config/
│   └── exercises.py           # Yoga, Squat, Basketbol, Futbol kural ve tolerans tanımları
│
├── core/
│   ├── geometry.py            # Vektörel açı ve eğim matematiği
│   ├── pose_detector.py       # YOLOv8-Pose iskelet çıkarıcı
│   ├── evaluator.py           # Kural & tolerans kontrolü ve geri bildirim motoru
│   ├── sound_alerts.py        # Asenkron sesli uyarı motoru (pyttsx3)
│   └── video_pose_extractor.py# Referans videolardan açı dizisi çıkarıcı
│
└── ui/
    └── overlay.py             # Şık yarı saydam HUD arayüzü ve eklem göstergeleri
```

---

## ⚡ Kurulum

Sisteminizde Python 3.10 veya 3.11 yüklü olmalıdır.

```bash
pip install -r requirements.txt
```

---

## 🎮 Kullanım

### 1. Kendi Kameran (Webcam) ile Başlatma:
```bash
python main.py
```

### 2. Eğitmen Videosu ile Yan Yana (Split-Screen) Çalıştırma:
Elinizde bir yoga eğitmeni videosu varsa:
```bash
python main.py --ref_video "egitmen_yoga.mp4"
```

### 3. Belirli Bir Mod ile Başlatma:
```bash
python main.py --mode fitness_squat
```
Desteklenen modlar:
- `yoga_warrior2` (Savaşçı 2 Duruşu)
- `yoga_tree` (Ağaç Duruşu)
- `fitness_squat` (Squat / Çömelme)
- `basketball_shot` (Basketbol Şut Formu)
- `football_strike` (Futbol Şut / Destek Ayağı Formu)

### 4. Klavye Kısayolları (Çalışırken):
- `1`: Yoga - Savaşçı 2 Modu
- `2`: Yoga - Ağaç Duruşu Modu
- `3`: Fitness - Squat Modu
- `4`: Basketbol - Şut Formu Modu
- `5`: Futbol - Vuruş Formu Modu
- `S`: Sesli uyarıları Aç / Kapat
- `Q` veya `ESC`: Çıkış

---

## 🛠️ Yeni Bir Spor / Hareket Nasıl Eklenir?

[exercises.py](file:///c:/Users/bugra/OneDrive/Masaüstü/image/config/exercises.py) dosyasına yeni bir sözlük eklemeniz yeterlidir:

```python
"boks_gardi": {
    "name": "Boks - Gard Pozisyonu",
    "type": "static",
    "rules": [
        {
            "id": "right_guard_elbow",
            "label": "Sağ Dirsek Gardı",
            "points": ["RIGHT_SHOULDER", "RIGHT_ELBOW", "RIGHT_WRIST"],
            "target_angle": 60,
            "tolerance": 15,
            "warn_low": "Dirseğini çok sıkma!",
            "warn_high": "Sağ elini çenene yakın tut, gardı düşürme!"
        }
    ]
}
```
