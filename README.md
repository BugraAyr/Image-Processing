# HareketKoçu — Referans Videoya Göre Hareket Analizi

Bir **orijinal (referans) video** seçersiniz; ardından aynı hareketi **başka bir videoda** ya da **canlı kamera karşısında** yaparsınız. Sistem iki hareketi YOLOv8-Pose ile iskelet üzerinden karşılaştırır, hareketin doğru yapılıp yapılmadığını puanlar ve yanlış yapılan yerlerde **Türkçe görsel + sesli uyarı** verir. Spora özel kural yazılmaz: basketbol, fitness, yoga, dans… herhangi bir referans video kullanılabilir.

## Hızlı başlangıç (Windows)

1. Python 3.10 veya 3.11 kurulu olsun.
2. Proje klasöründe **`baslat.bat`** dosyasına çift tıklayın. İlk çalıştırmada gerekli paketleri kurar, ardından tarayıcıda arayüzü açar.

Elle kurmak isterseniz:

```bash
pip install -r requirements.txt
python app.py          # http://127.0.0.1:5000
```

## Özellikler

**Analiz**
- YOLOv8-Pose ile her karede 17 anahtar nokta; kadrajda birden fazla kişi varsa hareketi yapan ana kişi takip edilir
- Kamera uzaklığından / kişinin boyundan bağımsız 9 eklem açısı (dirsek, omuz, kalça, diz, gövde eğimi)
- **DTW zaman hizalama**: daha hızlı/yavaş yapılan veya farklı anda başlayan hareketler eşleşir; uzun videolarda otomatik seyreltme
- **Üç ayrı puan**: poz doğruluğu, zamanlama (faz bazında) ve hareket genliği (kıpırdamadan duran yüksek puan alamaz)
- **Katılık seviyesi** (Başlangıç / Normal / İleri) ve **odak bölgesi** (Tüm vücut / Üst vücut / Alt vücut)
- **Otomatik ayna algılama**: eğitmeni ayna gibi takip eden kullanıcıda bile uyarılar kişinin kendi sağ/soluna göre verilir

**Video ile karşılaştırma**
- Kişiye otomatik yakınlaşan, 0.5× yavaş çekimli, **hata anlarında duran** yan yana karşılaştırma videosu; hatalı uzuv kırmızı, olması gereken konum **mavi kesikli çizgi + ok** ("Senin açın 171° → Olması gereken 129°")
- Hata anları galerisi, tıklanabilir zaman çizelgesi, 4 hareket fazının puanı ve tempo notu, eklem bazında tablo
- Oynatma hızı, kare kare ilerleme, önceki/sonraki hata; klavye kısayolları (Boşluk, ←/→, N/P)
- İndirilebilir çıktılar: **PDF rapor**, **açı tablosu (CSV/Excel)**, karşılaştırma videosu, ham JSON

**Canlı kamera**
- Referans solda oynarken kamera sağda analiz edilir; 3 sn geri sayım, anlık puan, renkli eklemler, **Türkçe sesli uyarı**
- Referans hızı 0.5× / 0.75× / 1×; her tekrar ayrı puanlanır; kesintisiz doğru yapılan süre (🔥 seri)
- **Kamera yerleşim rehberi**: "Biraz geri çekil — ayakların görünmüyor", "Kameraya biraz yaklaş" vb.
- **Oturumu kaydet**: kamera görüntüsü kaydedilir, bitince tek tıkla ayrıntılı (video) analize gönderilir
- Kamera tarama (birden fazla kamera), One Euro filtresiyle titremesiz iskelet

**Kullanılabilirlik**
- Video yükleme (ilerleme çubuklu), silme, **kesme** (uzun videodan yalnızca hareket bölümünü ayırma)
- **Geçmiş ve ilerleme grafiği**: aynı referansla yapılan tüm denemelerin puan gelişimi
- Ayarlar tarayıcıda hatırlanır; uzun analizler iptal edilebilir; sekme kapanınca kamera otomatik bırakılır
- Sunucu varsayılan olarak yalnızca bu bilgisayara açıktır (`HOST=0.0.0.0` ile ağa açılabilir)

## Komut satırı

```bash
python main.py --ref orijinal.mp4 --user test.mp4          # video ↔ video rapor + karşılaştırma videosu
python main.py --ref orijinal.mp4 --camera 0               # canlı kamera (OpenCV penceresi + sesli uyarı)
python main.py --ref orijinal.mp4 --user test.mp4 --live   # canlı modu videoyla dene
python main.py --mode fitness_squat                        # eski kural tabanlı mod (config/exercises.py)
```
Ek seçenekler: `--speed 0.75`, `--mirror auto|on|off`, `--level easy|normal|hard`, `--focus full|upper|lower`, `--slow 0.5`, `--no_pause`, `--no_voice`.

## Testler

```bash
python -m pytest -q
```

## Proje yapısı

```
app.py                 Flask web sunucusu (API, canlı MJPEG yayınları)
main.py                Komut satırı arayüzü
baslat.bat             Windows için tek tıkla kurulum + başlatma
templates/index.html   Web arayüzü
core/
  pose_detector.py     YOLOv8-Pose, ana kişi seçimi/takibi
  features.py          Eklem açıları, Türkçe uyarı metinleri, ayna dönüşümü
  comparator.py        Kare karşılaştırma, puanlama, katılık/odak, DTW, zamanlama
  motion.py            Videodan hareket çıkarımı + önbellek (cache/)
  offline.py           Video ↔ video analiz, fazlar, hata anları, CSV, JSON rapor
  live.py              Canlı kamera oturumu (kayıt, yerleşim rehberi, tekrarlar)
  filters.py           One Euro filtresi
  report_pdf.py        PDF rapor
  io_utils.py          Türkçe karakterli yollar için güvenli video/resim okuma-yazma
ui/render.py           İskelet, hayalet iskelet, düzeltme oku, Türkçe yazı çizimi
ui/video_composer.py   Yavaş çekimli, duraklamalı karşılaştırma videosu
tests/                 Birim testleri
docs/                  Ders raporu
videos/  results/  cache/   Yüklenen videolar, çıktılar, önbellek (git'e eklenmez)
coach.py, core/evaluator.py, config/exercises.py, ui/overlay.py   Eski kural tabanlı mod
```

## Benzer projeler ve ürünlerle karşılaştırma

| Ürün / proje | Öne çıkan özellik | HareketKoçu'ndaki karşılığı |
|---|---|---|
| [Kinovea](https://kinovea.org/) (açık kaynak) | İki videoyu yan yana senkronlama, açı ölçme, dışa aktarma | DTW ile otomatik senkron, otomatik açı ölçümü, CSV dışa aktarma |
| [Onform](https://apps.apple.com/US/app/id1490334045) (ticari) | Yan yana / üst üste karşılaştırma, yavaş çekim | Yan yana + hayalet iskelet, yavaş çekim, kare kare inceleme |
| [Kemtai](https://www.t3.com/reviews/kemtai) (ticari) | Canlı form puanı, tekrar başına puan, ilerleme takibi | Canlı puan, tekrar puanları, ilerleme grafiği, yerleşim rehberi |
| [dance-scoring](https://github.com/Ai-Rook/dance-scoring) | 9 açı + DTW, 0–100 puan, en kötü eklem vurgusu | Aynı yaklaşım + zamanlama/genlik puanı ve düzeltme okları |
| [Mimeflow](https://github.com/lguibr/Mimeflow) | Kayan pencereyle canlı eşleşme, seri/streak | Canlı modda ±0,8 sn pencere, 🔥 seri sayacı |
| [motion-tracker](https://github.com/MindDock/motion-tracker) | Referans kaydetme, DTW | Oturum kaydı → ayrıntılı analiz |

## Literatür

| Çalışma | Ana fikir | Bu projede |
|---|---|---|
| Pose Trainer (Chen & Yang, 2018) | OpenPose + normalizasyon + DTW | Açı özellikleri, DTW hizalama |
| Kinect Tai Chi değerlendirmesi (PMC6651850) | Kemik vektörleri + DTW, 0–100 puan | Açı farkından puan, referans merkezli puanlama |
| AIFit (CVPR 2021) | Tekrar ayırma, ayarlanabilir katılık, doğal dilde geri bildirim | Katılık seviyesi, Türkçe geri bildirim, tekrar puanları |
| SyncUp (2021) | Poz ve zamanlamanın ayrı ölçülmesi, en kötü anlara hızlı erişim | Zamanlama puanı, hata galerisi |
| One Euro Filter (CHI 2012) | Uyarlamalı alçak geçiren filtre | Canlı modda titreme filtresi |

## İpuçları ve sınırlamalar

- Tüm vücut (baştan ayak bileğine) görünmeli, ortam iyi aydınlatılmalı, mümkünse kadrajda tek kişi olmalı.
- Analiz 2B poz kullanır: referans ile kullanıcı **aynı açıdan** (önden ↔ önden, yandan ↔ yandan) çekilmelidir.
- Eşikler `core/comparator.py` (`TOLERANCES`), uyarı cümleleri `core/features.py` içinden değiştirilebilir.
- Daha yüksek doğruluk için `core/pose_detector.py` içindeki model `yolov8s-pose.pt` yapılabilir (daha yavaş; ilk çalıştırmada indirilir).

## Rapor

Ders proje raporu (1 sayfa): [docs/HareketKocu_Rapor.pdf](docs/HareketKocu_Rapor.pdf)
