"""
Analiz raporunu PDF'e dönüştürür (antrenöre / öğretmene gönderilebilir çıktı).
reportlab gerektirir: pip install reportlab
"""
import datetime
import os

_FONT_CANDIDATES = [
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/segoeuib.ttf"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
    ("/Library/Fonts/Arial.ttf", "/Library/Fonts/Arial Bold.ttf"),
]


def _register_fonts():
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    cands = list(_FONT_CANDIDATES)
    try:  # matplotlib (ultralytics ile birlikte gelir) DejaVu yazı tipini içerir
        import matplotlib
        d = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
        cands.append((os.path.join(d, "DejaVuSans.ttf"), os.path.join(d, "DejaVuSans-Bold.ttf")))
    except Exception:
        pass
    for reg, bold in cands:
        if os.path.exists(reg) and os.path.exists(bold):
            pdfmetrics.registerFont(TTFont("TR", reg))
            pdfmetrics.registerFont(TTFont("TR-B", bold))
            return "TR", "TR-B"
    return "Helvetica", "Helvetica-Bold"  # Türkçe karakterler eksik görünebilir


def build_pdf(report, out_path, results_dir):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    F, FB = _register_fonts()
    ink, muted, rule = colors.HexColor("#111827"), colors.HexColor("#4b5563"), colors.HexColor("#d1d5db")
    body = ParagraphStyle("b", fontName=F, fontSize=9.5, leading=13, textColor=ink, spaceAfter=4)
    h = ParagraphStyle("h", fontName=FB, fontSize=12, leading=15, spaceBefore=8, spaceAfter=4, textColor=ink)
    cell = ParagraphStyle("c", fontName=F, fontSize=8.5, leading=10.5, textColor=ink)
    cellh = ParagraphStyle("ch", parent=cell, fontName=FB, textColor=colors.white)

    def color_for(v):
        if v is None:
            return muted
        return colors.HexColor("#15803d") if v >= 75 else (colors.HexColor("#b45309") if v >= 50 else colors.HexColor("#b91c1c"))

    def pct(v):
        return "--" if v is None else f"%{v:.0f}"

    def tbl(rows, widths):
        t = Table([[Paragraph(str(c), cellh if i == 0 else cell) for c in r] for i, r in enumerate(rows)],
                  colWidths=[w * cm for w in widths], repeatRows=1)
        st = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")), ("LINEBELOW", (0, 0), (-1, -1), 0.4, rule),
              ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
        st += [("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f3f4f6")) for i in range(2, len(rows), 2)]
        t.setStyle(TableStyle(st))
        return t

    doc = SimpleDocTemplate(out_path, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm,
                            bottomMargin=1.5 * cm, title="Hareket Analizi Raporu")
    W = (A4[0] - 3.6 * cm) / cm
    created = datetime.datetime.fromtimestamp(report.get("created") or datetime.datetime.now().timestamp())
    S = [Paragraph("Hareket Analizi Raporu", ParagraphStyle("t", fontName=FB, fontSize=17, leading=21, textColor=ink)),
         Paragraph(f"Referans: <b>{report['reference']}</b> · Senin videon: <b>{report['user']}</b> · "
                   f"{created.strftime('%d.%m.%Y %H:%M')}", ParagraphStyle("m", parent=body, textColor=muted)),
         Spacer(1, 6)]

    sc = report.get("overall_score")
    big = ParagraphStyle("big", fontName=FB, fontSize=30, leading=34, textColor=color_for(sc))
    summary = Table([[Paragraph(pct(sc), big),
                      Paragraph(f"<b>{report['verdict']}</b><br/>{report['verdict_desc']}<br/>"
                                f"<font color='#4b5563'>Katılık: {report.get('strictness', 'normal')} · "
                                f"Odak: {report.get('focus_name', 'Tüm vücut')} · Ayna: {'evet' if report.get('mirrored') else 'hayır'}</font>",
                                body)]], colWidths=[3.4 * cm, (W - 3.4) * cm])
    summary.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BOX", (0, 0), (-1, -1), 0.6, rule),
                                 ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                                 ("LEFTPADDING", (0, 0), (-1, -1), 10)]))
    S += [summary, Spacer(1, 6)]
    t = report.get("tempo") or {}
    heads = ["Poz doğruluğu", "Zamanlama", "Hareket genliği"]
    vals = [pct(report.get("pose_score")), pct(report.get("timing_score")), pct(report.get("range_of_motion"))]
    if report.get("detail_score") is not None:
        heads.append("Duruş ve konum")
        vals.append(pct(report["detail_score"]))
    heads.append("Süre (sen / referans)")
    vals.append(f"{t.get('user_sec', '-')} sn / {t.get('ref_sec', '-')} sn")
    S += [tbl([heads, vals], [W / len(heads)] * len(heads)),
          Paragraph(t.get("message", ""), ParagraphStyle("tm", parent=body, textColor=muted, spaceBefore=3))]

    if report.get("tips"):
        S += [Paragraph("Öne çıkan düzeltmeler", h)]
        S += [Paragraph(f"{i}. {x}", body) for i, x in enumerate(report["tips"], 1)]

    prev = report.get("previous")
    if prev and prev.get("delta") is not None:
        d = prev["delta"]
        S += [Paragraph(f"Önceki denemeye göre: <b>{'+' if d >= 0 else ''}{d:.0f} puan</b> "
                        f"(önceki %{prev['score']:.0f})", body)]

    reps = report.get("reps") or []
    if len(reps) > 1:
        S += [Paragraph("Tekrarlar", h),
              tbl([["Tekrar", "Zaman aralığı", "Puan", "Poz", "Zamanlama", "Genlik", "Öne çıkan hata"]] +
                  [[f"{r['index']}{' ★' if r['index'] == report.get('best_rep') else ''}",
                    f"{r['start']:.1f}–{r['end']:.1f} sn", pct(r.get("score")), pct(r.get("pose_score")),
                    pct(r.get("timing_score")), pct(r.get("range_of_motion")), r.get("top_issue") or "—"]
                   for r in reps], [1.6, 2.8, 1.5, 1.5, 2.0, 1.6, W - 11.0])]

    S += [Paragraph("Hareket fazları", h),
          tbl([["Faz", "Referans aralığı", "Poz puanı", "Süre oranı", "Öne çıkan hata"]] +
              [[p["name"], f"{p['ref_start']}–{p['ref_end']} sn", pct(p.get("score")),
                (f"{p['timing']['ratio']:.2f}" if p.get("timing") else "-"),
                (p.get("top_issue") or "—") + (f" ({p['tempo_note']})" if p.get("tempo_note") else "")]
               for p in report.get("phases", [])], [2.6, 3.0, 2.0, 2.0, W - 9.6])]

    def fv(v, u):
        if v is None:
            return "—"
        if isinstance(v, str):
            return v
        return f"{v:.0f}°" if u == "°" else (f"{v:.2f}".replace(".", ",") + "×" if u == "x" else f"{v:.0f} {u}".strip())

    if report.get("measures"):
        S += [Paragraph("Ölçümler (hareket başına)", h),
              tbl([["Ölçüm", "Sen", "Referans", "Değerlendirme"]] +
                  [[m["label"], fv(m["user"], m["unit"]), fv(m["ref"], m["unit"]), m.get("note") or "Referansla uyumlu"]
                   for m in report["measures"]], [6.2, 2.0, 2.2, W - 10.4])]
    if report.get("details"):
        S += [Paragraph("Duruş ve konum (x = gövde boyu)", h),
              tbl([["Ölçüm", "Uyum", "Sen (ort.)", "Referans (ort.)", "Farklı kare", "Öneri"]] +
                  [[d["label"], pct(d["score"]), fv(d["user"], d["unit"]), fv(d["ref"], d["unit"]),
                    f"%{d['wrong_ratio']:.0f}", d.get("tip") or "—"] for d in report["details"]],
                  [3.6, 1.5, 1.9, 2.4, 1.9, W - 11.3])]

    S += [Paragraph("Eklem bazında analiz", h),
          tbl([["Eklem", "Uyum", "Ort. sapma", "Hatalı kare", "Öneri"]] +
              [[j["label"], pct(j["score"]), f"{j['mean_error']}°", f"%{j['wrong_ratio']:.0f}", j.get("tip") or "—"]
               for j in report.get("joints", [])], [4.4, 1.6, 2.0, 2.0, W - 10.0])]

    kps = [k for k in (report.get("key_poses") or []) if k.get("image")
           and os.path.exists(os.path.join(results_dir, k["image"]))]
    if kps:
        from PIL import Image as PILImage
        cells, caps = [], []
        cw = (W / 2) * cm - 6
        for k in kps:
            iw, ih = PILImage.open(os.path.join(results_dir, k["image"])).size
            cells.append(Image(os.path.join(results_dir, k["image"]), width=cw, height=cw * ih / iw))
            caps.append(Paragraph(f"<b>{k['name']}</b> · {pct(k.get('score'))}"
                                  + (f"<br/>{k['feedback']}" if k.get("feedback") else ""), cell))
        rows = []
        for i in range(0, len(cells), 2):
            rows.append(cells[i:i + 2] + [""] * (2 - len(cells[i:i + 2])))
            rows.append(caps[i:i + 2] + [""] * (2 - len(caps[i:i + 2])))
        kt = Table(rows, colWidths=[(W / 2) * cm] * 2)
        kt.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 3),
                                ("RIGHTPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
        S += [KeepTogether([Paragraph("Anahtar pozlar (sol: referans, sağ: sen)", h), kt])]

    evs = report.get("events") or []
    if evs:
        for k, e in enumerate(evs):
            parts = [Paragraph("Farklar (hata anları)", h)] if k == 0 else []
            parts += [Paragraph(f"<b>{'Küçük sapma' if e.get('severity') == 'warn' else 'Hata'} {e['index']}</b> · {e['joint']} · {e['start']:.1f}–{e['end']:.1f} sn — {e['message']}"
                               + (f" (senin açın {e['user_angle']:.0f}°, olması gereken {e['ref_angle']:.0f}°)"
                                  if e.get("user_angle") is not None else
                                  (f" (sende {fv(e['user_value'], e.get('unit'))}, referansta {fv(e['ref_value'], e.get('unit'))})"
                                   if e.get("user_value") is not None else "")), body)]
            for x in (e.get("also") or []):
                if x.get("message"):
                    parts.append(Paragraph(f"&nbsp;&nbsp;+ {x['message']}"
                                           + (f" ({x['user_angle']:.0f}° → {x['ref_angle']:.0f}°)"
                                              if x.get("user_angle") is not None else ""), body))
            snap = e.get("snapshot")
            p = os.path.join(results_dir, snap) if snap else None
            if p and os.path.exists(p):
                from PIL import Image as PILImage
                iw, ih = PILImage.open(p).size
                w = min(W, 10.5) * cm
                parts.append(Image(p, width=w, height=w * ih / iw))
            parts.append(Spacer(1, 6))
            S.append(KeepTogether(parts))

    rel = report.get("reliability") or []
    if rel:
        S += [Paragraph("Değerlendirilemeyen bölümler", h)]
        S += [Paragraph(f"{'Referans video' if r['who'] == 'ref' else 'Senin videon'} {r['start']:.1f}–{r['end']:.1f} sn: "
                        f"{', '.join(r['joints'])}", body) for r in rel]
        S += [Paragraph("Bu anlarda eklem net algılanamadı (hızlı hareket / bulanıklık); yanlış uyarı vermemek için "
                        "bu eklemler o karelerde karşılaştırılmadı.", ParagraphStyle("rn", parent=body, textColor=muted))]
    S += [Spacer(1, 6), Paragraph("HareketKoçu ile oluşturuldu · YOLOv8-Pose + DTW tabanlı analiz",
                                  ParagraphStyle("f", parent=body, fontSize=7.5, textColor=muted))]
    doc.build(S)
    return out_path
