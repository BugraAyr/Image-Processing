#!/usr/bin/env python3
"""
Ders raporunu (docs/HareketKocu_Rapor.pdf) yeniden üretir.

    python tools/build_report.py

ReportLab gerekir (pip install reportlab). Türkçe karakterler için TrueType yazı tipi bulunur
(DejaVu Sans, yoksa Arial); bulunamazsa ya da bir Türkçe harf yazı tipinde yoksa betik hata verir:
sessizce kutucuklu bir PDF üretmez. PDF önce .tmp'ye yazılır, sonra os.replace ile yerine konur.

Yöntem bölümündeki her iddianın dosya:satır kaynağı aşağıdaki SOURCES listesindedir.
"""
import os
import sys

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "HareketKocu_Rapor.pdf")

NAVY = colors.HexColor("#1b2433")
BLUE = colors.HexColor("#2a5bd7")
GREY = colors.HexColor("#555b66")
ZEBRA = colors.HexColor("#f2f4f8")
LINE = colors.HexColor("#c9ced8")

# ---------------------------------------------------------------- yazı tipi (sessiz hata koruması)
TR_CHARS = "ğüşıöçĞÜŞİÖÇâîû°×≈±→↔·−"


def _candidates():
    dirs = []
    try:
        import matplotlib
        dirs.append(os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf"))
    except ImportError:
        pass
    dirs += ["C:/Windows/Fonts", "/usr/share/fonts/truetype/dejavu", "/Library/Fonts",
             "/System/Library/Fonts/Supplemental"]
    sets = [("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf"),
            ("arial.ttf", "arialbd.ttf", "ariali.ttf"),
            ("Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf")]
    for names in sets:
        for d in dirs:
            paths = [os.path.join(d, n) for n in names]
            if all(os.path.isfile(p) for p in paths):
                yield paths


def register_fonts():
    for paths in _candidates():
        fonts = {}
        try:
            for key, p in zip(("DR", "DB", "DI"), paths):
                fonts[key] = TTFont(key, p)
        except Exception:
            continue
        # her Türkçe harf (ve kullanılan simgeler) yazı tipinde var mı?
        missing = sorted({c for c in TR_CHARS if ord(c) not in fonts["DR"].face.charToGlyph})
        if missing:
            print("uyarı: %s eksik harf %s, sıradaki yazı tipi deneniyor" % (paths[0], "".join(missing)))
            continue
        for f in fonts.values():
            pdfmetrics.registerFont(f)
        pdfmetrics.registerFontFamily("DR", normal="DR", bold="DB", italic="DI", boldItalic="DB")
        print("yazı tipi:", paths[0])
        return paths[0]
    sys.exit("HATA: Türkçe karakterleri destekleyen DejaVu Sans / Arial bulunamadı; PDF üretilmedi.")


# ---------------------------------------------------------------- kaynak tablosu (iddia -> dosya:satır)
SOURCES = [
    ("MediaPipe Pose Landmarker (33 nokta → 17 vücut noktası); kayıtlı videoda heavy, canlıda full model; YOLOv8 isteğe bağlı", "core/pose_detector.py"),
    ("Ağ girişi 640 px; küçük kişide kırpıp ikinci kez çıkarım", "core/pose_detector.py:233,356-358"),
    ("8 eklem açısı + gövde eğimi (9 özellik), üç noktadan arccos", "core/features.py:31-51,77-111"),
    ("Açılar piksel konumuna değil açıya bağlı: boy/uzaklık değişmez", "core/features.py:77-84"),
    ("Kayıtlı videoda gecikmesiz yerel ikinci derece uyum (±0,1 sn, yavaş harekette ±0,3 sn), güvenle ağırlıklı; hatalı kare ve kısa boşluk onarımı, güvenin kayan medyanı; gizli eklemler ±0,3 sn düz eğriyle", "core/features.py:239-487; scripts/keypoint_stability.py"),
    ("Aynı kişi kararı: güveni en az 0,1 olan noktaların boyu ve konumu", "core/features.py:144-217"),
    ("Canlı modda One Euro filtresi", "core/filters.py:1-6; core/live.py:28,92"),
    ("DTW: maliyet = ağırlıklı ortalama açı farkı (en çok 90°), Sakoe-Chiba bandı, geri izleme", "core/comparator.py:139-151,190-204,232-268"),
    ("Altdizi DTW: referansın tekrarlarını kullanıcı dizisinde bulur", "core/comparator.py:336-366"),
    ("DTW'ye karşı doğrusal hizalama temeli ve karşılaştırma deneyi", "core/evaluation.py:24-30,133-182; scripts/evaluate.py:1-12"),
    ("Tolerans eğrisi (Normal: 12°/28°/50°), eklem benzerliği, ağırlıklı RMS ceza", "core/comparator.py:21-26,54-66"),
    ("Durum: tamam / uyarı / hata eşikleri", "core/comparator.py:69-74"),
    ("Genel = 0,85·poz·(0,55+0,45·genlik) + 0,15·zamanlama", "core/analysis.py:54-57,416-419"),
    ("Hata olayı: |Δ|>uyarı eşiği ≥0,2 sn; uyarı ≥0,5 sn; eklem eklem izlenir", "core/analysis.py:129-142"),
    ("Ayna gibi takip eden kullanıcı otomatik algılanır", "core/analysis.py:358-371"),
    ("Canlı mod: DTW yerine geçmiş 0,8 sn / gelecek 0,25 sn penceresi", "core/live.py:10,81"),
    ("Hizalı yan yana video: DTW'nin eşlediği referans karesi + kullanıcı karesi, kişiyi izleyen kırpma", "core/aligned.py:1-8,28"),
    ("Sonuç ekranında 0,25×/0,5×/1× oynatma, varsayılan 0,5×", "static/js/views/results.js:337,555"),
    ("Bindirme: referans iskeleti kullanıcının videosuna taşınır", "core/overlay.py:1-34,126-135"),
    ("Pelvis = kalça orta noktası, her karede; eksik kalça enterpolasyonla, \"konum tahmini\" işareti", "core/overlay.py:71-76,109-123,462"),
    ("Ölçek = DTW eşli karelerde gövde boyu oranının medyanı (klip başına bir değer)", "core/overlay.py:78-106"),
    ("Yansıma yalnız kullanıcı referansın aynası ise; dönme yok", "core/overlay.py:126-135,384"),
    ("Referans %55 opaklıkla cv2.addWeighted, hatalı uç noktaya kırmızı çizgi", "core/overlay.py:54,303-329"),
    ("\"Ref k82 = Kullanıcı k98\" etiketi ve DTW yolu / köşegen çizimi", "core/overlay.py:332-359,470-476"),
    ("Hizalı ve hizasız (aynı kare no, ham konum) sürümler; yalnız zaman / yalnız konum", "core/overlay.py:62-65,145-152"),
    ("Bilinen doğruya karşı ölçüm: zaman bükülmüş ve küçültülmüş kopyalar", "tools/make_cases.py; scripts/alignment_check.py"),
    ("Top: HSV turuncu eşik, elips biçimli açma+kapama, kontur (alan, çember benzerliği, doluluk)", "core/ball.py:28-30,60-69,84-93"),
    ("Top atış yayı: en küçük kareler ile x(t) doğrusal, y(t) ikinci derece (parabol), çıkış açısı", "core/ball.py:9-11,139-184"),
    ("Biyomekanik: diz yükü, bırakış dirseği, bırakış yüksekliği, sıçrama; gövde boyuna normalize", "core/biomechanics.py:1-6,102-111"),
    ("Top ve biyomekanik analiz hattına bağlı", "core/analysis.py:482-489"),
    ("Arayüz: ES modülleri, derleme adımı yok, görünümler dinamik import", "templates/index.html:89; static/js/main.js:9-12"),
    ("Arayüz ve geri bildirim Türkçe/İngilizce (i18n JSON)", "static/js/i18n.js:10; static/i18n/tr.json, en.json"),
    ("Canlı kare tarayıcıdan sunucuya POST edilir; kamerayı tarayıcı açar", "app.py:491; static/js/views/perform.js:111"),
    ("HTML rapor (yazdır/PDF) dışa aktarımı", "static/js/views/results.js:171-213"),
    ("Sesli geri bildirim: önceden üretilmiş TR/EN klipler (VoxCPM2, Whisper ile denetim) + Web Audio tonları", "README.md:84-86,135; static/js/audio.js:3-16"),
    ("Projede MediaPipe yok (bağımlılıklar)", "requirements.txt (opencv, ultralytics, torch, numpy, flask, imageio-ffmpeg, pillow)"),
]


# ---------------------------------------------------------------- stiller
def styles():
    base = dict(fontName="DR", textColor=colors.HexColor("#1d2330"), alignment=TA_LEFT)
    return {
        "title": ParagraphStyle("title", fontName="DB", fontSize=15.5, leading=19.5, textColor=NAVY),
        "meta": ParagraphStyle("meta", fontName="DR", fontSize=8, leading=11, textColor=GREY, alignment=2),
        "h1": ParagraphStyle("h1", fontName="DB", fontSize=11.5, leading=14, textColor=BLUE,
                             spaceBefore=7, spaceAfter=3, keepWithNext=1),
        "h2": ParagraphStyle("h2", fontName="DB", fontSize=9.4, leading=12, textColor=NAVY,
                             spaceBefore=4, spaceAfter=1, keepWithNext=1),
        "p": ParagraphStyle("p", fontSize=9, leading=12.6, spaceAfter=3, **base),
        "li": ParagraphStyle("li", fontSize=9, leading=12.4, leftIndent=11, bulletIndent=1, spaceAfter=1.6, **base),
        "cell": ParagraphStyle("cell", fontSize=8.2, leading=10.4, **base),
        "cellb": ParagraphStyle("cellb", fontName="DB", fontSize=8.2, leading=10.4, textColor=NAVY),
        "head": ParagraphStyle("head", fontName="DB", fontSize=8.2, leading=10.4, textColor=colors.white),
        "small": ParagraphStyle("small", fontSize=7.4, leading=10, textColor=GREY, fontName="DR"),
    }


def table(rows, widths, st, head=True, bold_first=True):
    data = []
    for r, row in enumerate(rows):
        cells = []
        for c, v in enumerate(row):
            style = st["head"] if (head and r == 0) else (st["cellb"] if (bold_first and c == 0) else st["cell"])
            cells.append(Paragraph(v, style))
        data.append(cells)
    t = Table(data, colWidths=widths, repeatRows=1 if head else 0)
    ts = [("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
          ("TOPPADDING", (0, 0), (-1, -1), 2.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
          ("LINEBELOW", (0, 0), (-1, -1), 0.3, LINE)]
    if head:
        ts.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    for r in range(2 if head else 1, len(rows), 2):
        ts.append(("BACKGROUND", (0, r), (-1, r), ZEBRA))
    t.setStyle(TableStyle(ts))
    return t


def bullets(items, st):
    return [Paragraph(x, st["li"], bulletText="•") for x in items]


# ---------------------------------------------------------------- akış şeması (ReportLab çizimi)
def flow_diagram(width):
    boxes = [("1 Video", "kayıt ya da canlı kamera"),
             ("2 Poz", "MediaPipe Pose, 33→17 nokta"),
             ("3 Özellik", "8 eklem açısı + gövde eğimi"),
             ("4 Temizleme", "yerel uyum / One Euro"),
             ("5 Hizalama", "DTW (altdizi + klasik)"),
             ("6 Karşılaştırma", "tolerans, puan, hata olayları"),
             ("7 Çıktı", "yan yana video, bindirme, rapor")]
    row = [boxes[:4], boxes[4:]]
    bw, bh, gap = (width - 3 * 14) / 4, 30, 14
    H = 2 * bh + 22
    d = Drawing(width, H)
    pos = []
    for r, items in enumerate(row):
        y = H - bh - r * (bh + 16)
        # ikinci sıra soldan sağa devam eder (kutular 5-6-7)
        for c, (t1, t2) in enumerate(items):
            x = c * (bw + gap)
            pos.append((x, y))
            hi = (r == 1 and c == 2)
            d.add(Rect(x, y, bw, bh, rx=4, ry=4, fillColor=colors.HexColor("#e8efff") if hi else colors.white,
                       strokeColor=BLUE if hi else LINE, strokeWidth=1))
            d.add(String(x + bw / 2, y + bh - 12, t1, fontName="DB", fontSize=8.4, fillColor=NAVY, textAnchor="middle"))
            d.add(String(x + bw / 2, y + 7, t2, fontName="DR", fontSize=6.5, fillColor=GREY, textAnchor="middle"))

    def arrow(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=BLUE, strokeWidth=1.2))
        if abs(y1 - y2) < 0.1:
            d.add(Polygon([x2, y2, x2 - 4, y2 + 2.5, x2 - 4, y2 - 2.5], fillColor=BLUE, strokeColor=BLUE))
        else:
            d.add(Polygon([x2, y2, x2 - 2.5, y2 + 4, x2 + 2.5, y2 + 4], fillColor=BLUE, strokeColor=BLUE))
    for i in range(3):
        x, y = pos[i]
        arrow(x + bw, y + bh / 2, pos[i + 1][0], y + bh / 2)
    # 4 -> 5: son sütundan alt satırın başına dirsekli ok
    x4, y4 = pos[3]
    x5, y5 = pos[4]
    ym = y4 - 8
    d.add(Line(x4 + bw / 2, y4, x4 + bw / 2, ym, strokeColor=BLUE, strokeWidth=1.2))
    d.add(Line(x4 + bw / 2, ym, x5 + bw / 2, ym, strokeColor=BLUE, strokeWidth=1.2))
    arrow(x5 + bw / 2, ym, x5 + bw / 2, y5 + bh)
    for i in (4, 5):
        x, y = pos[i]
        arrow(x + bw, y + bh / 2, pos[i + 1][0], y + bh / 2)
    return d


# ---------------------------------------------------------------- içerik
def build_story(st, width):
    S = []
    S.append(Spacer(1, 1))

    # 1
    S.append(Paragraph("1. Amaç", st["h1"]))
    S.append(Paragraph(
        "Doğru kabul edilen bir referans (eğitmen) videosundaki hareketi, kullanıcının videosu veya canlı kamera "
        "görüntüsüyle karşılaştırıp hareketin doğru yapılıp yapılmadığını puanlayan ve hatalı anlarda <i>hangi eklemde, "
        "hangi yönde, kaç derece</i> sapma olduğunu Türkçe (ve İngilizce) yazılı ve sesli olarak bildiren bir sistem "
        "geliştirmek. Spora özel kural yazılmaz; hareket, referans videodan öğrenilir. Projede iki basketbol hareketi "
        "(sıçrayarak şut, duran şut) örnek olarak bulunur.", st["p"]))

    # 2
    S.append(Paragraph("2. Kullanılan teknolojiler", st["h1"]))
    rows = [["Katman", "Teknoloji", "Kullanım amacı"],
            ["Poz tahmini", "MediaPipe Pose Landmarker (Google): kayıtlı videoda heavy, canlıda full model; YOLOv8-Pose seçenek",
             "Her karede 33 nokta, 17 vücut noktasına eşlenir (omuz, dirsek, kalça, diz…)"],
            ["Görüntü işleme / hesap", "OpenCV, NumPy", "Video okuma, çizim, kırpma; açı, DTW, puan, top bulma, bindirme"],
            ["Zaman hizalama", "Dinamik Zaman Bükmesi (DTW)", "Farklı hızda / farklı anda başlayan hareketleri eşleştirme"],
            ["Filtreleme", "Gecikmesiz yerel ikinci derece uyum (kayıtlı), One Euro filtresi (canlı)",
             "Anahtar nokta titremesini azaltma"],
            ["Çıktı", "Pillow, imageio-ffmpeg (H.264)", "Hizalı yan yana video, saydam bindirme videosu, Türkçe yazılar"],
            ["Web / arayüz", "Flask (REST API); HTML5, CSS, modüler JavaScript (ES modülleri, derleme yok), Canvas",
             "Panel, grafikler, canlı kamera (tarayıcı kareleri sunucuya yollar), Türkçe/İngilizce arayüz (i18n), HTML rapor"],
            ["Sesli uyarı", "Önceden üretilmiş TR/EN ses klipleri (VoxCPM2, Whisper ile denetlenmiş) ve Web Audio tonları",
             "İnternetsiz, anlaşılır sesli koçluk"],
            ["Dil / sürüm", "Python 3.10+, Git, GitHub", "Uygulama kodu ve paylaşım"]]
    S.append(table(rows, [34 * mm, 62 * mm, width - 96 * mm], st))

    # 3
    S.append(Paragraph("3. Kullanılan yöntemler", st["h1"]))
    S.append(Paragraph(
        "Sistem klasik sinyal ve görüntü işleme hattıdır; yalnızca kişiyi ve anahtar noktaları bulan adım bir sinir ağıdır. "
        "Sonrasındaki açı, filtreleme, hizalama, puanlama, bindirme ve top takibi klasik yöntemlerle yapılır.", st["p"]))
    S.append(flow_diagram(width))
    S.append(Spacer(1, 4))

    m = []
    m.append(("3.1 Poz tahmini (MediaPipe Pose)",
              "Her karede kişi bulunur; MediaPipe Pose Landmarker'ın 33 noktası 17 COCO vücut noktasına (burun, omuzlar, "
              "dirsekler, bilekler, kalçalar, dizler, ayak bilekleri) eşlenir, görünürlük değeri güven olarak kullanılır "
              "(0,35 altı ve görüntü dışındaki noktalar kullanılmaz). Kayıtlı videoda daha doğru heavy, canlı kamerada hızlı full model kullanılır. Model "
              "kişiyi bulamazsa (uzaktaki küçük kişi) kare içinde kırpılmış pencerelerde yeniden aranır; küçük görünen kişi "
              "kırpılıp ikinci kez çıkarılır. POSE_BACKEND=yolo ile eski YOLOv8-Pose kullanılabilir (core/pose_detector.py)."))
    m.append(("3.2 Boydan bağımsız özellikler (eklem açıları)",
              "Piksel konumu yerine açı kullanılır: 8 eklem açısı (iki dirsek, omuz, kalça, diz) ve gövde eğimi. Her açı üç "
              "noktadan hesaplanır: θ = arccos((A−B)·(C−B) / |A−B||C−B|). Açılar kişinin boyuna, kameraya uzaklığına ve "
              "kadrajdaki yerine bağlı değildir (core/features.py)."))
    m.append(("3.3 Filtreleme (One Euro ve yerel uyum)",
              "Anahtar noktalar kare kare titrer; bazı kliplerde (yoga akışları, küçük ya da kısmen görünen kişi) MediaPipe "
              "tüm vücudu tek bir karede başka yere koyar, kişiyi birkaç kare kaybeder ya da bir eklemin güveni 0,35 eşiği "
              "çevresinde gidip gelir. Kayıtlı videoda böyle kareler ve 0,15 sn'ye kadar boşluklar komşu karelerden kurulur. "
              "Her koordinata ±0,1 sn içinde, güvenle ağırlıklı yerel ikinci derece eğri uydurulur (gecikme yok, sıçramanın "
              "tepe noktası korunur); yavaş harekette ±0,3 sn'lik eğri karıştırılır. Güven kayan medyanla düzeltilir, böylece "
              "eklemler yanıp sönmez. Kesik çizilen gizli eklemler (yandan çekimde uzak bacak) ölçülmez, sıçramasın diye "
              "±0,3 sn'lik eğriyle çizilir. Aynı kişi kararı güveni en az 0,1 olan noktaların boyuyla verilir (yalnız güvenli "
              "noktalarla yandan plankta kişi her iki karede bir yarı boya düşüyordu). Kütüphanenin 33 videosunda bir eklemin çizim biçiminin değişmesi 2334'ten 528'e, tek "
              "karelik sıçramalar 1349'dan 61'e iner (scripts/keypoint_stability.py). Canlı modda sonraki kareler henüz "
              "olmadığından One Euro filtresi kullanılır: yavaşken çok, hızlıyken az yumuşatır (core/features.py, core/filters.py)."))
    m.append(("3.4 DTW ile zaman hizalama",
              "İki kişi aynı hareketi farklı hızda yapar. Dinamik Zaman Bükmesi (DTW), kullanıcının her karesini referanstaki "
              "uygun ana eşler; kare çifti maliyeti ağırlıklı ortalama açı farkıdır (en çok 90°) ve Sakoe-Chiba bandıyla "
              "sınırlanır. Altdizi DTW, videoda referansın kaç tekrarının olduğunu ve nerede başlayıp bittiğini bulur "
              "(bekleme süreleri yok sayılır). DTW'nin değeri, doğrusal hizalamayla (iki videoyu baştan sona orantılayan eşleme) "
              "karşılaştırılarak ölçülür: scripts/evaluate.py hız bükme deneyinde ikisini aynı puanlama ile sınar. Canlı modda DTW "
              "yerine, kullanıcının pozu referansta geçmiş 0,8 sn ve gelecek 0,25 sn penceresindeki en iyi kareyle kıyaslanır "
              "(core/comparator.py, core/analysis.py, core/live.py, scripts/evaluate.py)."))
    m.append(("3.5 Eklem bazlı tolerans, puan ve hata olayları",
              "Açı farkı e, eklem benzerliğine s(e) = clip(1 − (e − tamam)/(sıfır − tamam), 0, 1) ile çevrilir (Normal "
              "seviyede tamam 12°, uyarı 28°, sıfır 50°; Başlangıç/İleri seviyeleri eşikleri değiştirir). Kare puanı "
              "ağırlıklı RMS ceza ile hesaplanır: tek büyük hata çok küçük hatadan pahalıdır. Genel = 0,85 · Poz · "
              "(0,55 + 0,45 · Genlik) + 0,15 · Zamanlama. Her eklem ayrı izlenir; fark uyarı eşiğini en az 0,2 sn aşarsa "
              "<i>hata olayı</i> olur ve hangi eklemin hangi yönde düzeltileceği yazılır. Ayna gibi takip eden kullanıcı "
              "otomatik algılanır (core/comparator.py, core/analysis.py)."))
    m.append(("3.6 Hizalı yan yana video",
              "Kullanıcının her karesi için DTW'nin eşlediği referans karesi solda, kullanıcı sağda gösterilir; iki panel de "
              "kişiyi yumuşak bir kırpma penceresiyle izler. Videoya yalnız ham piksel yazılır; iskelet ve açı çizimlerini "
              "tarayıcı anahtar noktalardan vektör olarak çizer, bu yüzden dil ya da katman değişince yeniden üretim "
              "gerekmez. Sonuç ekranında oynatma varsayılan 0,5× hızdadır (core/aligned.py)."))
    m.append(("3.7 Bindirme: referans kullanıcının videosunda",
              "Referans iskeleti, DTW'nin eşlediği anda, kullanıcının kendi videosuna tek bir tüm-vücut dönüşümüyle "
              "taşınır: p = s·F·(p_ref − pelvis_ref) + pelvis_kullanıcı. Pelvis kalçaların orta noktasıdır (her karede; "
              "kalça görünmüyorsa komşu karelerden enterpolasyon ve \"konum tahmini\" işareti). s, DTW ile eşlenmiş "
              "kare çiftlerinde gövde boyu oranının medyanıdır; aynı poz karşılaştırıldığı için öne eğilmenin 2B "
              "kısalması ölçeği bozmaz (tüm klip medyanı bir duraklamada 1,14 veriyordu, çift medyanı 1,00). F yalnız "
              "kullanıcı referansın aynası ise yatay yansımadır. Dönme yoktur: kameralar düz, dönme de karşılaştırmak "
              "istediğimiz gövde eğimini silerdi. Uzuvlar tek tek taşınmaz, fark görünür kalır. Referans %55 opaklıkla "
              "cv2.addWeighted ile çizilir, kullanıcı turuncu, tolerans dışı eklemler kırmızı; her karede \"Ref k84 = "
              "Kullanıcı k104\" etiketi ve DTW yolu küçük bir grafikte görünür. Aynı analiz hizasız bir sürüm ve ikisini "
              "kare kare yan yana koyan bir video da üretir (aynı kare numarası, referans kendi konumunda). Bilinen doğruya "
              "karşı (MediaPipe heavy): duraklamalı kopyada DTW ortalama 0,49 kare (aynı kare no: 13,9), küçültülmüş "
              "kopyada ölçek 0,587 (doğrusu 0,6) ve eklem uzaklığı 0,07 gövde boyu (hizasız 4,66); yoga akışında 0,68 kare "
              "ve 0,597. Tüm vücut dönüşümü bilinen bir kol farkının %100'ünü gösterir; her karede Procrustes %76'sını, "
              "uzuv uzuv oturtma %0'ını (core/overlay.py, scripts/alignment_check.py, scripts/spatial_ablation.py)."))
    m.append(("3.8 Top takibi ve parabolik atış yayı",
              "Yalnızca klasik görüntü işleme: HSV uzayında turuncu/deri rengi eşiği, elips çekirdekli morfolojik açma ve kapama "
              "(gürültüyü siler, topun siyah dikişlerini kapatır), sonra kontur süzgeci (alan, yarıçap aralığı, çember "
              "benzerliği, doluluk). Aday toplar bileğe yakın başlayarak izlenir; bırakış sonrası uçuş noktalarına en küçük "
              "kareler ile yatayda doğru, düşeyde ikinci derece eğri (parabol) uydurulup çıkış açısı bulunur. Top "
              "görünmüyorsa sonuç boş döner ve analiz yine tamamlanır (core/ball.py)."))
    m.append(("3.9 Biyomekanik ölçümler",
              "Şut için diz yükü, bırakış anındaki dirsek açısı, bırakış yüksekliği ve sıçrama yüksekliği ölçülür; "
              "uzaklıklar kişinin gövde boyuna bölündüğü için kameraya uzaklıktan bağımsızdır ve referansla karşılaştırılır "
              "(core/biomechanics.py)."))
    for h, txt in m:
        S.append(KeepTogether([Paragraph(h, st["h2"]), Paragraph(txt, st["p"])]))
    S.append(Paragraph(
        "<b>Arayüz ve çıktılar.</b> Arayüz, derleme gerektirmeyen modüler JavaScript (ES modülleri) ile yazılmıştır; "
        "Türkçe/İngilizce metinler tek bir i18n sözlüğünden gelir. Sonuç ekranı genel ve bileşen puanlarını, hareket "
        "fazlarını, eklem tablosunu, kare kare zaman çizelgesini ve hata anlarını gösterir; yazdırılabilir bir HTML rapor "
        "dışa aktarılabilir.", st["p"]))

    # 4
    S.append(Paragraph("4. Kullanım alanları", st["h1"]))
    S.append(Paragraph(
        "Sistem hareketi referans videodan öğrendiği için aşağıdaki alanlarda, o alana özel kural yazılmadan "
        "kullanılabilir. Bunlar olası kullanım senaryolarıdır; basketbol dışındaki alanlarda ayrı bir doğrulama "
        "yapılmamıştır.", st["p"]))
    rows = [["Alan", "Sistem nasıl kullanılır"],
            ["Spor antrenmanı (basketbol şutu, diğer branşlar)",
             "Antrenör ya da usta oyuncu referans videoyu çeker; sporcu kendi denemesini yükler ya da canlı yapar. "
             "Sistem diz, dirsek, bırakış gibi ayrıntıları ve zamanlamayı karşılaştırır. Tenis servisi, golf vuruşu, "
             "atletizm gibi branşlar için yeni referans eklemek yeter."],
            ["Yoga / pilates poz düzeltme",
             "Eğitmenin doğru pozu referans olur; kullanıcının duruşu eklem açılarıyla karşılaştırılıp hangi uzvun kaç "
             "derece düzeltileceği söylenir. Poz sabit olduğundan hizalama kolaydır."],
            ["Fizyoterapi / rehabilitasyon",
             "Fizyoterapist hastaya doğru egzersizi gösterir; hasta evde yapar, sistem tekrarları sayıp açı genliğini "
             "ve zamanlamayı kontrol eder. Aşırı ya da eksik hareket genliği gösterilir. Tıbbi tanı yerine geçmez."],
            ["Uzaktan eğitim / beden eğitimi dersleri",
             "Öğretmen referansı bir kez kaydeder; öğrenciler video yükler. Öğretmen çok sayıda denemeyi tek tek izlemek "
             "yerine puanlara ve hata anlarına bakar."],
            ["Dans / koreografi",
             "Koreograf bir figürü referans verir; dansçı yapar, sistem hangi uzuvun ne zaman ayrıldığını gösterir. "
             "Bindirme videosu form farkını doğrudan gösterir."],
            ["Ergonomi / iş güvenliği duruş kontrolü",
             "Doğru kaldırma ya da oturma duruşu referans olur; çalışanın gövde eğimi ve diz/kalça açıları karşılaştırılır. "
             "Gövde eğimi ve eklem açıları zaten ölçülen özelliklerdir."]]
    S.append(table(rows, [46 * mm, width - 46 * mm], st))

    S.append(Paragraph("Sınırlamalar", st["h2"]))
    S.extend(bullets([
        "<b>2B ve tek kamera:</b> referans ve kullanıcı benzer açıdan çekilmelidir; bakış açısı farklıysa izdüşüm açıları "
        "değişir ve puan düşer (projedeki sıçrayarak şut klipleri farklı açılardan çekildiği için bunu gösterir).",
        "<b>17 nokta:</b> el ve ayak parmakları yoktur; el parmak duruşu ya da ayak tabanı gibi ayrıntı gerektiren "
        "hareketler (yoga el mudraları, ayak basışı) bu modelle ayırt edilemez.",
        "<b>Zor pozlar:</b> yere yakın, ters ya da kendi üstünü kapatan pozlarda (çömelme, köprü, baş-aşağı) anahtar "
        "nokta algılaması zorlaşabilir; tüm vücut görünmeli, ışık yeterli olmalıdır.",
        "Rapor tıbbi ya da mesleki karar aracı değildir; geri bildirim eğitim amaçlıdır.",
    ], st))
    S.append(Paragraph(
        "<b>Gelecek çalışma:</b> 3B poz (MotionBERT) ile açıdan bağımsız karşılaştırma; el ve ayak ayrıntısı isteyen yoga gibi "
        "dallar için 33 noktalı MediaPipe Pose'un alternatif olarak denenmesi (projede şu an kullanılmıyor); kullanıcı "
        "çalışmasıyla doğrulama.", st["p"]))

    # 5
    S.append(Paragraph("5. Sonuçlar", st["h1"]))
    rows = [["Karşılaştırma (demo videolar, Normal seviye)", "Poz", "Zamanlama", "Genlik", "Genel", "Değerlendirme"],
            ["orijinal.mp4 ↔ orijinal.mp4 (aynı video)", "%100", "%100", "%100", "%100", "Mükemmel"],
            ["orijinal.mp4 ↔ test.mp4 (farklı kişi, benzer şut)", "%75,9", "%84,5", "%77,7", "%70,7", "İyi · 4 hata anı"],
            ["orijinal.mp4 ↔ hareketsiz duran kişi", "%66,5", "%72,0", "%0,8", "%42,1", "Hatalı"]]
    t = table(rows, [60 * mm, 14 * mm, 22 * mm, 15 * mm, 15 * mm, width - 126 * mm], st, bold_first=False)
    S.append(t)
    S.append(Spacer(1, 3))
    S.append(Paragraph(
        "Sistem aynı hareketi tam puanla, benzer ama farklı hareketi orta puanla, hareketsizliği düşük puanla "
        "değerlendirerek doğru ve hatalı hareketi ayırt edebilmiştir. Bu üç ölçüm projenin ilk sürümünde alınmıştır; "
        "sonraki sürümlerde (v3) değerler yeniden ölçülmedi ve bu raporda yeni sayı uydurulmadı. Güncel sürümün "
        "deneyleri (uzaklık bağımsızlığı, hız bükme ve bekleme eklemeli DTW–doğrusal karşılaştırma, yumuşatmanın "
        "titreşimi azaltması) <font name='DB'>python scripts/evaluate.py</font> ile yeniden üretilebilir. Eski ölçümde "
        "referanstaki en büyük fark, dizin yukarı çekildiği (≈94°) anda kullanıcının bacağını düz tuttuğu (≈168°) "
        "bölümde bulunmuştur; 2 çekirdekli işlemcide (GPU yok) poz çıkarma ≈8,8 kare/sn, canlı mod 7–9 kare/sn "
        "çalışmıştır.", st["p"]))

    S.append(Paragraph(
        "Kaynaklar: [1] Chen &amp; Yang, Pose Trainer, arXiv:2006.11718, 2020 · [2] Kinect tabanlı ev rehabilitasyonu için DTW "
        "değerlendirmesi, PMC6651850 · [3] Fieraru vd., AIFit, CVPR 2021 · [4] SyncUp, arXiv:2107.13847, 2021 · [5] Casiez vd., "
        "1€ Filter, CHI 2012 · [6] Google MediaPipe Pose Landmarker; Ultralytics YOLOv8, 2023 · [7] Zhu vd., MotionBERT, ICCV 2023. Kaynak kod: "
        "github.com/BugraAyr/Image-Processing", st["small"]))
    return S


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("DR", 7.4)
    canvas.setFillColor(GREY)
    canvas.drawRightString(A4[0] - 16 * mm, 9 * mm, "HareketKoçu · Ders Raporu · sayfa %d" % doc.page)
    canvas.restoreState()


def build():
    register_fonts()
    st = styles()
    W, _H = A4
    lm = rm = 16 * mm
    width = W - lm - rm
    tmp = OUT + ".tmp"
    doc = SimpleDocTemplate(tmp, pagesize=A4, leftMargin=lm, rightMargin=rm, topMargin=13 * mm, bottomMargin=15 * mm,
                            title="HareketKoçu - Ders Raporu", author="Buğra Ayrancı")

    head = Table([[Paragraph("HareketKoçu: Referans Videoya Göre<br/>Hareket Doğruluğu Analizi", st["title"]),
                   Paragraph("Eskişehir Osmangazi Üniversitesi<br/>Görüntü İşleme · Dönem Projesi<br/>"
                             "Buğra Ayrancı · 152120221055 · Kasım 2026", st["meta"])]],
                 colWidths=[width * 0.66, width * 0.34])
    head.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEBELOW", (0, 0), (-1, 0), 1.2, BLUE),
                              ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                              ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    doc.build([head] + build_story(st, width), onFirstPage=on_page, onLaterPages=on_page)
    os.replace(tmp, OUT)
    print("yazıldı:", OUT)


if __name__ == "__main__":
    build()
