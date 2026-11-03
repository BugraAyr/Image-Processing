# HareketKoçu — Referans Videoya Göre Hareket Analizi

Bir **orijinal (referans) video** seçersiniz; ardından aynı hareketi **başka bir videoda** ya da **canlı kamera karşısında** yaparsınız. Sistem iki hareketi YOLOv8-Pose ile iskelet üzerinden karşılaştırır, hareketin doğru yapılıp yapılmadığını puanlar ve yanlış yapılan yerlerde **Türkçe görsel + sesli uyarı** verir.

## Nasıl çalışır?

1. **İskelet çıkarımı** – Her karede 17 anahtar nokta (YOLOv8-Pose). Kadrajda birden fazla kişi varsa hareketi yapan ana kişi takip edilir.
2. **Açı özellikleri** – Dirsekler, omuzlar (kol yüksekliği), kalçalar (bacak kaldırma), dizler ve gövde eğimi. Açılar kamera uzaklığından ve kişinin boyundan bağımsızdır.
3. **Zaman hizalama (DTW)** – Video modunda kullanıcı hareketi daha hızlı/yavaş yapsa ya da farklı anda başlasa bile iki hareket otomatik hizalanır.
4. **Karşılaştırma** – Eklem başına açı farkı → doğru (yeşil) / küçük sapma (sarı) / hatalı (kırmızı). Büyük hatalar skoru daha çok düşürür. Hareketin genliği de ölçülür (sabit duran biri yüksek puan alamaz).
5. **Ayna modu** – Kullanıcı eğitmeni ayna gibi takip ediyorsa (sağ yerine sol kol) otomatik algılanır; uyarılar yine kullanıcının kendi sol/sağına göre verilir.
6. **Geri bildirim** – "Sağ dizini daha fazla bük (~25°)", "Sol kolunu daha yukarı kaldır" gibi uyarılar; kullanıcının üzerine referans pozun **hayalet iskeleti** çizilir.

## Kurulum

```bash
pip install -r requirements.txt
```

## Web arayüzü (önerilen)

```bash
python app.py
```
Tarayıcıda `http://127.0.0.1:5000` açılır.

- **1. Referans** – Proje klasöründeki videolar (örn. `orijinal.mp4`) otomatik listelenir; yenisini “Video yükle” ile ekleyebilirsiniz (`videos/` klasörüne kaydedilir).
- **Video ile Karşılaştır** – Kendi videonuzu seçin → *Karşılaştırmayı Başlat*. Sonuçta:
  genel skor, poz uyumu, hareket genliği, tempo, yan yana karşılaştırma videosu, kare kare zaman çizelgesi,
  4 hareket fazının skoru, eklem bazında tablo, tıklanabilir hata anları, indirilebilir video + JSON rapor.
- **Canlı Kamera** – Referans soldan oynar, siz sağda kameradan hareketi yaparsınız. 3 sn geri sayım, anlık skor,
  renkli eklemler, Türkçe sesli uyarı (tarayıcı sesi), tekrar skorları ve oturum özeti. Hız 0.5× / 0.75× / 1× seçilebilir.
  Kamera yerine bir video da seçilebilir (test için).
- **Geçmiş** – Önceki analiz raporlarını tekrar açar.

## Komut satırı

```bash
python main.py --ref orijinal.mp4 --user test.mp4          # video ↔ video rapor + karşılaştırma videosu
python main.py --ref orijinal.mp4 --camera 0               # canlı kamera (OpenCV penceresi + sesli uyarı)
python main.py --ref orijinal.mp4 --user test.mp4 --live   # canlı modu videoyla dene
python main.py --mode fitness_squat                        # eski kural tabanlı mod (config/exercises.py)
```
Ek seçenekler: `--speed 0.75`, `--mirror auto|on|off`, `--no_voice`.

## Proje yapısı

```
app.py                 Flask web sunucusu (API + canlı MJPEG yayınları)
main.py                Komut satırı arayüzü
templates/index.html   Web arayüzü
core/
  pose_detector.py     YOLOv8-Pose, ana kişi seçimi/takibi
  features.py          Eklem açıları, uyarı metinleri, ayna dönüşümü
  comparator.py        Kare karşılaştırma, skor, DTW zaman hizalama
  motion.py            Videodan hareket çıkarımı + cache/
  offline.py           Video ↔ video analiz, rapor ve karşılaştırma videosu
  live.py              Canlı kamera oturumu
ui/render.py           İskelet / hayalet iskelet / Türkçe yazı çizimi
results/               Üretilen raporlar ve videolar
cache/                 Analiz edilmiş videoların iskelet önbelleği
coach.py, core/evaluator.py, config/exercises.py, ui/overlay.py   Eski kural tabanlı mod
```

## İpuçları

- Kamera tüm vücudu (baştan ayak bileğine) görmeli; ışık yeterli olmalı.
- Referans ile benzer açıdan (yan / ön) çekim en doğru sonucu verir.
- Uyarı eşiklerini `core/comparator.py` içindeki `TOL_OK`, `TOL_WARN`, `ZERO_AT` ile, uyarı cümlelerini `core/features.py` içinden değiştirebilirsiniz.
