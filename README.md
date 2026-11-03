# HareketKoçu — Referans Videoya Göre Hareket Analizi

Bir **orijinal (referans) video** seçersiniz; ardından aynı hareketi **başka bir videoda** ya da **canlı kamera karşısında** yaparsınız. Sistem iki hareketi YOLOv8-Pose ile iskelet üzerinden karşılaştırır, hareketin doğru yapılıp yapılmadığını puanlar ve yanlış yapılan yerlerde **Türkçe görsel + sesli uyarı** verir.

## Nasıl çalışır?

1. **İskelet çıkarımı** – Her karede 17 anahtar nokta (YOLOv8-Pose). Kadrajda birden fazla kişi varsa hareketi yapan ana kişi takip edilir.
2. **Açı özellikleri** – Dirsekler, omuzlar (kol yüksekliği), kalçalar (bacak kaldırma), dizler ve gövde eğimi. Açılar kamera uzaklığından ve kişinin boyundan bağımsızdır.
3. **Zaman hizalama (DTW)** – Video modunda kullanıcı hareketi daha hızlı/yavaş yapsa ya da farklı anda başlasa bile iki hareket otomatik hizalanır.
4. **Karşılaştırma** – Eklem başına açı farkı → doğru (yeşil) / küçük sapma (sarı) / hatalı (kırmızı). Büyük hatalar skoru daha çok düşürür. Hareketin genliği de ölçülür (sabit duran biri yüksek puan alamaz).
5. **Ayna modu** – Kullanıcı eğitmeni ayna gibi takip ediyorsa (sağ yerine sol kol) otomatik algılanır; uyarılar yine kullanıcının kendi sol/sağına göre verilir.
6. **Geri bildirim** – "Sağ dizini daha fazla bük (~25°)", "Sol kolunu daha yukarı kaldır" gibi uyarılar; kullanıcının üzerine referans pozun **hayalet iskeleti** çizilir.
7. **Üç ayrı skor** – Poz doğruluğu, zamanlama (her fazı referansa göre ne kadar sürede yaptığın) ve hareket genliği.
8. **Katılık seviyesi** – Başlangıç / Normal / İleri: açı toleransları seviyeye göre değişir.
9. **Titreşim filtresi** – Canlı modda anahtar noktalar One Euro filtresiyle yumuşatılır.

### Karşılaştırma videosu
- Kişiye **otomatik yakınlaştırma** (uzaktan çekilmiş videolarda bile iskelet net görünür)
- Varsayılan **0.5× yavaş çekim** (0.25× / 1× seçilebilir)
- Her hata anında video **durur**: hatalı uzuv kırmızı, olması gereken konum **mavi kesikli çizgi + yay ok**, "Senin açın 171° → Olması gereken 129°" kartı
- Giriş kartı (renklerin anlamı), altta numaralı hata işaretli zaman çizelgesi, sonda özet kartı
- Arayüzde: oynatma hızı, kare kare ilerleme, önceki/sonraki hata, **hata anları galerisi**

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
Ek seçenekler: `--speed 0.75`, `--mirror auto|on|off`, `--level easy|normal|hard`, `--slow 0.5`, `--no_pause`, `--no_voice`.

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
  filters.py           One Euro filtresi (anahtar nokta yumuşatma)
ui/render.py           İskelet / hayalet iskelet / düzeltme oku / Türkçe yazı çizimi
ui/video_composer.py   Yavaş çekimli, duraklamalı karşılaştırma videosu üretici
results/               Üretilen raporlar ve videolar
cache/                 Analiz edilmiş videoların iskelet önbelleği
coach.py, core/evaluator.py, config/exercises.py, ui/overlay.py   Eski kural tabanlı mod
```

## Literatürdeki benzer çalışmalar ve sistemdeki karşılıkları

| Çalışma | Ana fikir | Bu projede |
|---|---|---|
| Pose Trainer (Chen & Yang, 2018) | OpenPose + gövde boyuna göre normalizasyon + DTW ile doğru/yanlış form | Açı özellikleri, DTW hizalama |
| Kinect Tai Chi değerlendirmesi (PMC6651850) | Kemik vektörleri + DTW, açı farkı → 0-100 skor, uzman puanlarıyla r=0.86 | Açı farkından skor, referans merkezli puanlama |
| AIFit (Fieraru vd., CVPR 2021) | 3B poz, tekrar ayırma, ayarlanabilir "katılık", doğal dilde geri bildirim | Katılık seviyesi, Türkçe cümle geri bildirim, tekrar skorları |
| SyncUp (2021) | Poz benzerliği ve zamanlamanın ayrı ölçülmesi, vücut bölgesi renklendirme, en kötü anlara "spotlight" | Ayrı zamanlama skoru, renkli eklemler, hata galerisi |
| Poze (2024) | MotionBERT ile 3B poz + DTW + eklem bazlı z-skor, uzman videolarına göre | Gelecek iş: 3B poz, birden fazla referans |
| Fitness-AQA (Parmar vd., 2022) | Gerçek salon videolarında poz tahmininin zorlukları | Görünürlük kontrolü, sınırlamalar |
| One Euro Filter (Casiez vd., 2012) | Uyarlamalı alçak geçiren filtre | Canlı modda titreme filtresi |

## İpuçları

- Kamera tüm vücudu (baştan ayak bileğine) görmeli; ışık yeterli olmalı.
- Referans ile benzer açıdan (yan / ön) çekim en doğru sonucu verir.
- Uyarı eşiklerini `core/comparator.py` içindeki `TOL_OK`, `TOL_WARN`, `ZERO_AT` ile, uyarı cümlelerini `core/features.py` içinden değiştirebilirsiniz.

## Rapor

Ders proje raporu: [docs/HareketKocu_Ders_Raporu.pdf](docs/HareketKocu_Ders_Raporu.pdf)
