"""
Anlaşılır yan yana karşılaştırma videosu üretici.

- Giriş kartı (ne izleneceğini anlatır)
- Yavaş çekim (varsayılan 0.5x)
- Her hata anında video DURUR: hatalı uzuv kırmızı, olması gereken konum mavi kesikli
  çizgi + yay ok ile gösterilir; "Senin açın / Olması gereken" kartı çıkar
- Altta renkli zaman çizelgesi (hata anları numaralı) ve oynatma imleci
- Kapanışta özet kartı
Ayrıca her hata anı için açıklamalı bir JPEG kaydedilir (arayüzdeki galeri için).
"""
import os

import cv2
import numpy as np

from core.features import FEATURES
from core.io_utils import imwrite, open_video
from ui import render as R

PANEL_H = 720
PANEL_MAX_W = 640
BAR_H = 140
BG = (23, 16, 11)
BAR_BG = (34, 26, 19)
FEATURE_BY_ID = {f["id"]: f for f in FEATURES}


def _swap(fid):
    return fid.replace("left", "#").replace("right", "left").replace("#", "right")


def _video_writer(path, w, h, fps):
    try:
        import imageio_ffmpeg
        gen = imageio_ffmpeg.write_frames(path, (w, h), fps=fps, codec="libx264", pix_fmt_in="bgr24",
                                          pix_fmt_out="yuv420p", quality=7, macro_block_size=2,
                                          output_params=["-movflags", "+faststart"])
        gen.send(None)
        return "ffmpeg", gen
    except Exception as e:  # pragma: no cover
        print(f"[video] imageio-ffmpeg kullanılamadı ({e}); mp4v ile yazılıyor.")
        return "cv2", cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))


PANEL_ASPECT = 0.75  # genişlik / yükseklik (3:4)


def compute_crops(motion, aspect=PANEL_ASPECT, pad=1.55, min_frac=0.4):
    """
    Kişiyi takip eden yumuşak bir kırpma penceresi hesaplar (otomatik yakınlaştırma).
    Uzaktan çekilmiş videolarda kişi küçük kalıyordu; bu sayede iskelet ve oklar net görünür.
    Dönüş: (T,4) [x, y, w, h] tamsayı dizisi
    """
    W, H = motion.width, motion.height
    T = len(motion)
    cx = np.full(T, np.nan)
    cy = np.full(T, np.nan)
    hh = np.full(T, np.nan)
    for t in range(T):
        if not motion.detected[t]:
            continue
        k = motion.kpts[t]
        v = k[k[:, 2] > 0.3]
        if len(v) < 4:
            continue
        x1, y1 = v[:, 0].min(), v[:, 1].min()
        x2, y2 = v[:, 0].max(), v[:, 1].max()
        cx[t], cy[t] = (x1 + x2) / 2, (y1 + y2) / 2
        hh[t] = max(y2 - y1, (x2 - x1) / aspect)
    valid = ~np.isnan(cx)
    if not valid.any():
        return np.tile(np.array([0, 0, W, H]), (T, 1))
    idx = np.arange(T)
    cx = np.interp(idx, idx[valid], cx[valid])
    cy = np.interp(idx, idx[valid], cy[valid])
    win = max(3, int(motion.fps * 0.5)) | 1
    ker = np.ones(win) / win
    cx = np.convolve(np.pad(cx, win // 2, mode="edge"), ker, mode="valid")
    cy = np.convolve(np.pad(cy, win // 2, mode="edge"), ker, mode="valid")
    ch = np.nanpercentile(hh[valid], 90) * pad          # sabit boy: zıplama/titreme olmasın
    ch = float(np.clip(ch, H * min_frac, H))
    cw = ch * aspect
    if cw > W:
        cw = W
        ch = cw / aspect
    out = np.zeros((T, 4), np.int32)
    for t in range(T):
        x = int(np.clip(cx[t] - cw / 2, 0, W - cw))
        y = int(np.clip(cy[t] - ch / 2 + ch * 0.03, 0, H - ch))
        out[t] = (x, y, int(cw), int(ch))
    return out


def _panel(frame, kpts, crop=None):
    if crop is not None:
        x, y, w, h = (int(v) for v in crop)
        frame = frame[y:y + h, x:x + w]
        if kpts is not None:
            kpts = kpts.copy()
            kpts[:, 0] -= x
            kpts[:, 1] -= y
    h, w = frame.shape[:2]
    s = min(PANEL_MAX_W / w, PANEL_H / h)
    nw, nh = int(w * s) // 2 * 2, int(h * s) // 2 * 2
    return cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR), R.scale_kpts(kpts, s)


def _val(v, unit):
    return f"{v:.0f}°" if unit == "°" else f"{v:.2f}".replace(".", ",") + " x"


def _fit_text(text, max_w, size, bold=True, min_size=14):
    while R.text_width(text, size, bold) > max_w and size > min_size:
        size -= 1
    return size


def _chip(texts, img, x, y, label, color, size=18, bg=(15, 12, 9)):
    tw = int(R.text_width(label, size, True))
    R.rounded_rect(img, (x, y), (x + tw + 26, y + size + 16), bg, radius=9, alpha=0.75)
    cv2.rectangle(img, (x + 6, y + 6), (x + 9, y + size + 10), color, -1)
    texts.append((label, (x + 15, y + 6), size, (255, 255, 255), True))


class _Timeline:
    """Alt bardaki renkli skor şeridi + numaralı hata işaretleri."""

    def __init__(self, frames, events, width, height=22):
        n = max(1, len(frames))
        self.w, self.h = width, height
        strip = np.full((height, width, 3), (60, 52, 45), np.uint8)
        for f in frames:
            x1 = int(f["i"] / n * width)
            x2 = max(x1 + 1, int((f["i"] + 1) / n * width))
            col = (45, 38, 32) if f["score"] is None else R.score_color(f["score"])
            strip[:, x1:x2] = col
        self.strip = strip
        self.n = n
        self.events = [(int(e["peak_i"] / n * width), e["index"], e.get("severity", "bad")) for e in events]

    def draw(self, canvas, x0, y0, i, texts):
        canvas[y0:y0 + self.h, x0:x0 + self.w] = (self.strip * 0.75).astype(np.uint8)
        px = x0 + int((i + 0.5) / self.n * self.w)
        canvas[y0:y0 + self.h, x0:px] = self.strip[:, :px - x0]
        for ex, k, sev in self.events:
            cx = x0 + ex
            if sev != "bad":  # küçük sapma: numarasız küçük sarı işaret
                tri = np.array([[cx, y0 - 2], [cx - 4, y0 - 9], [cx + 4, y0 - 9]], np.int32)
                cv2.fillPoly(canvas, [tri], R.C_WARN, cv2.LINE_AA)
                continue
            tri = np.array([[cx, y0 - 2], [cx - 7, y0 - 13], [cx + 7, y0 - 13]], np.int32)
            cv2.fillPoly(canvas, [tri], R.C_BAD, cv2.LINE_AA)
            texts.append((str(k), (cx - 4 * len(str(k)), y0 - 31), 13, (255, 255, 255), True))
        cv2.line(canvas, (px, y0 - 4), (px, y0 + self.h + 4), (255, 255, 255), 2, cv2.LINE_AA)


def _title_card(W, H, report, slow, n_events):
    img = np.full((H, W, 3), BG, np.uint8)
    t = []
    cx = W // 2

    def center(text, y, size, color, bold=True):
        size = _fit_text(text, W - 60, size, bold)
        t.append((text, (cx - R.text_width(text, size, bold) / 2, y), size, color, bold))

    center("HAREKET KARŞILAŞTIRMA", H * 0.22, 40, (255, 255, 255))
    center(f"Referans: {report['reference']}   ·   Sen: {report['user']}", H * 0.22 + 62, 20, (200, 200, 200), False)
    lines = [
        ("Sol: REFERANS (doğru hareket)   ·   Sağ: SEN", (220, 220, 220)),
        ("Mavi silik iskelet: senin vücuduna oturtulmuş doğru poz", R.C_REF),
        ("Yeşil = doğru   ·   Sarı = küçük sapma   ·   Kırmızı = hatalı", (220, 220, 220)),
        (f"Video {slow:g}x hızında oynar" + (f", {n_events} hata anında durup açıklar" if n_events else ""), (220, 220, 220)),
    ]
    for k, (txt, col) in enumerate(lines):
        center(txt, H * 0.45 + k * 44, 22, col, False)
    R.draw_texts(img, t)
    return img


def _summary_card(W, H, report):
    img = np.full((H, W, 3), BG, np.uint8)
    t = []
    sc = report["overall_score"]
    col = R.score_color(sc)
    cx, cy, r = W // 2, int(H * 0.25), 92
    cv2.circle(img, (cx, cy), r, (56, 38, 29), 14, cv2.LINE_AA)
    if sc is not None:
        cv2.ellipse(img, (cx, cy), (r, r), -90, 0, 360 * sc / 100, col, 14, cv2.LINE_AA)
    txt = "--" if sc is None else f"%{int(round(sc))}"
    t.append((txt, (cx - R.text_width(txt, 52, True) / 2, cy - 36), 52, col, True))
    v = report["verdict"]
    t.append((v, (cx - R.text_width(v, 34, True) / 2, cy + r + 24), 34, col, True))
    stats = [("Poz doğruluğu", report.get("pose_score")), ("Zamanlama", report.get("timing_score")),
             ("Hareket genliği", report.get("range_of_motion"))]
    y = cy + r + 90
    bw = min(220, (W - 80) // 3)
    x0 = cx - int(bw * 1.5)
    for k, (name, val) in enumerate(stats):
        x = x0 + k * bw
        R.rounded_rect(img, (x + 6, y), (x + bw - 6, y + 70), (45, 34, 26), radius=12, alpha=1.0)
        t.append((name, (x + 20, y + 10), 15, (180, 180, 180), False))
        vt = "--" if val is None else f"%{int(round(val))}"
        t.append((vt, (x + 20, y + 30), 26, R.score_color(val), True))
    y += 100
    tips = report.get("tips") or []
    head = "Odaklanman gerekenler:" if tips else "Belirgin bir hata yok, harika!"
    t.append((head, (60, y), 22, (255, 255, 255), True))
    for k, tip in enumerate(tips[:3]):
        s = _fit_text(f"{k + 1}. {tip}", W - 120, 22, False)
        t.append((f"{k + 1}. {tip}", (80, y + 40 + k * 36), s, (225, 225, 225), False))
    R.draw_texts(img, t)
    return img


def render_comparison_video(ref, user, frames, u2r, mirrored, events, report, out_path, slow=0.5,
                            pause_on_errors=True, snapshot_prefix=None, progress_cb=None,
                            intro_sec=3.0, pause_sec=3.5, outro_sec=5.0, zoom=True, key_poses=None):
    """
    Dönüş: (her kullanıcı karesinin çıktı videosundaki zamanı [sn], hata anı görsel yolları)
    key_poses verilirse her biri için "image" alanı (kaydedilen görselin adı) doldurulur.
    """
    ref_crops = compute_crops(ref) if zoom else [None] * len(ref)
    user_crops = compute_crops(user) if zoom else [None] * len(user)

    # Referans panelleri: kırpılıp iskeleti çizilmiş halde JPEG olarak bellekte tutulur
    # (ham kareleri tutmak uzun / yüksek çözünürlüklü videolarda GB'larca bellek harcıyordu)
    cap_r = open_video(ref.video_path)
    ref_panels, ref_kps = [], []
    try:
        j = 0
        while True:
            ok, fr = cap_r.read()
            if not ok:
                break
            rp, rk = _panel(fr, ref.kp(j), ref_crops[min(j, len(ref_crops) - 1)])
            R.draw_skeleton(rp, rk, None, base_color=R.C_REF)
            ref_panels.append(cv2.imencode(".jpg", rp, [cv2.IMWRITE_JPEG_QUALITY, 92])[1])
            ref_kps.append(rk)
            j += 1
    finally:
        cap_r.release()
    if not ref_panels:
        raise ValueError("Referans video okunamadı")

    cap_u = open_video(user.video_path)
    try:
        return _render(cap_u, ref, user, frames, u2r, mirrored, events, report, out_path, slow, pause_on_errors,
                       snapshot_prefix, progress_cb, intro_sec, pause_sec, outro_sec, ref_panels, ref_kps,
                       user_crops, key_poses or [])
    finally:
        cap_u.release()


def _render(cap_u, ref, user, frames, u2r, mirrored, events, report, out_path, slow, pause_on_errors,
            snapshot_prefix, progress_cb, intro_sec, pause_sec, outro_sec, ref_panels, ref_kps, user_crops,
            key_poses):
    ok, f0 = cap_u.read()
    if not ok:
        raise ValueError("Kullanıcı videosu okunamadı")
    pr = cv2.imdecode(ref_panels[0], cv2.IMREAD_COLOR)
    pu, _ = _panel(f0, None, user_crops[0])
    ph = max(pr.shape[0], pu.shape[0])
    W = pr.shape[1] + pu.shape[1] + 12
    W = max(W, 900)
    W += W % 2
    H = ph + BAR_H
    H += H % 2
    fps = user.fps
    rep = max(1, int(round(1.0 / max(slow, 0.05))))  # her kare kaç kez yazılacak

    kind, writer = _video_writer(out_path, W, H, fps)
    out_frames = [0]

    def emit(img, count=1):
        for _ in range(count):
            if kind == "ffmpeg":
                writer.send(np.ascontiguousarray(img))
            else:
                writer.write(img)
        out_frames[0] += count

    timeline = _Timeline(frames, events, W - 40)
    ev_at = {e["peak_i"]: e for e in events if e.get("severity", "bad") == "bad"}
    n_bad = len(ev_at)
    kp_at = {k["user_i"]: k for k in key_poses}
    n_reps = len(report.get("reps") or [])
    # Hareket dışı (bekleme) bölümler videoya alınmaz; her tekrarın 0,4 sn öncesi/sonrası gösterilir
    inside = np.array([not f.get("outside") for f in frames], dtype=bool)
    margin = max(1, int(0.4 * fps))
    show = inside.copy()
    for d in range(1, margin + 1):
        show[:-d] |= inside[d:]
        show[d:] |= inside[:-d]
    if not show.any():
        show[:] = True
    video_times = []
    snaps = [None] * len(events)
    try:
        emit(_title_card(W, H, report, slow if rep > 1 else 1.0, n_bad if pause_on_errors else 0),
             int(intro_sec * fps))

        n = len(user)
        recent = []
        shown = {"msg": None, "level": None, "until": -1}
        fu = f0
        for i in range(n):
            if i > 0:
                ok, fu = cap_u.read()
                if not ok:
                    break
            fr = frames[i]
            if not show[i]:
                video_times.append(round(out_frames[0] / fps, 3))
                continue
            j = min(int(u2r[min(i, len(u2r) - 1)]), len(ref_panels) - 1)
            rp = cv2.imdecode(ref_panels[j], cv2.IMREAD_COLOR)
            rk = ref_kps[j]
            up, uk = _panel(fu, user.kp(i), user_crops[min(i, len(user_crops) - 1)])
            status = {jd["id"]: jd["status"] for jd in fr["joints"]}
            if uk is not None and rk is not None:
                R.draw_ghost(up, rk, uk, flip=mirrored, alpha=0.45)
            R.draw_skeleton(up, uk, status)

            canvas = np.full((H, W, 3), BG, np.uint8)
            x_r = (W - (rp.shape[1] + up.shape[1] + 12)) // 2
            canvas[0:rp.shape[0], x_r:x_r + rp.shape[1]] = rp
            ox = x_r + rp.shape[1] + 12
            canvas[0:up.shape[0], ox:ox + up.shape[1]] = up
            texts = []
            _chip(texts, canvas, x_r + 12, 12, "REFERANS", R.C_REF)
            _chip(texts, canvas, ox + 12, 12, "SEN", (255, 255, 255))
            if rep > 1:
                _chip(texts, canvas, x_r + 12, 52, f"{slow:g}x yavaş çekim", (180, 180, 180), size=14)
            if n_reps > 1 and fr.get("rep"):
                _chip(texts, canvas, ox + 12, 52, f"Tekrar {fr['rep']}/{n_reps}", R.C_OK, size=14)

            if fr["score"] is not None:
                recent.append(fr["score"])
            recent = recent[-8:]
            sc = float(np.mean(recent)) if recent else None
            col = R.score_color(sc)
            bx2 = ox + up.shape[1] - 12
            R.rounded_rect(canvas, (bx2 - 128, 12), (bx2, 82), (15, 12, 9), radius=12, alpha=0.8, border=col)
            texts.append(("BENZERLİK", (bx2 - 116, 18), 13, (200, 200, 200), True))
            texts.append((f"%{int(round(sc))}" if sc is not None else "--", (bx2 - 116, 35), 32, col, True))

            # ---- alt bar
            y0 = ph
            cv2.rectangle(canvas, (0, y0), (W, H), BAR_BG, -1)
            if fr["feedback"] and fr["level"]:
                shown.update(msg=fr["feedback"], level=fr["level"], until=i + int(fps * 0.7))
            elif i > shown["until"]:
                shown.update(msg=None, level=None)
            if fr.get("outside"):
                stripe, tag, msg = (150, 150, 150), "BEKLEME", "Hareket dışı bölüm (puanlanmaz)"
            elif fr["score"] is None:
                stripe, tag, msg = (150, 150, 150), "BİLGİ", "Kişi algılanamadı / referansta hareket yok"
            elif shown["msg"] is None:
                stripe, tag, msg = R.C_OK, "DOĞRU", "Referansla uyumlu"
            elif shown["level"] == "bad":
                stripe, tag, msg = R.C_BAD, "UYARI", shown["msg"]
            else:
                stripe, tag, msg = R.C_WARN, "İPUCU", shown["msg"]
            cv2.rectangle(canvas, (0, y0), (7, H), stripe, -1)
            texts.append((tag, (22, y0 + 12), 15, stripe, True))
            tsec = f"{i / fps:0.1f} sn"
            texts.append((tsec, (W - 20 - R.text_width(tsec, 15, True), y0 + 12), 15, (170, 170, 170), True))
            texts.append((msg, (22, y0 + 34), _fit_text(msg, W - 44, 28), (255, 255, 255), True))
            timeline.draw(canvas, 20, H - 34, i, texts)

            base_canvas = canvas.copy()
            R.draw_texts(canvas, texts)
            emit(canvas, rep)
            kp = kp_at.get(i)
            if kp is not None and snapshot_prefix:  # anahtar poz görseli (referans | sen)
                still = canvas[0:ph].copy()
                path = f"{snapshot_prefix}_poz{key_poses.index(kp) + 1}.jpg"
                sc_ = 0.6
                if imwrite(path, cv2.resize(still, (int(still.shape[1] * sc_), int(still.shape[0] * sc_)),
                                            interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85]):
                    kp["image"] = os.path.basename(path)
            video_times.append(round((out_frames[0] - rep) / fps, 3))

            # ---- hata anında dur ve açıkla
            ev = ev_at.get(i)
            if ev is not None:  # hata anı: açıklamalı kare (galeri için her zaman, video için isteğe bağlı)
                fz = base_canvas
                feat_u = FEATURE_BY_ID.get(ev["joint_id"])   # ayrıntı ölçümlerinde (duruş vb.) eklem yok
                feat_r = FEATURE_BY_ID.get(_swap(ev["joint_id"]) if mirrored else ev["joint_id"])
                # kullanıcı panelinde düzeltme oku (orijinal koordinatlarda çizip panel üzerine)
                up2, uk2 = _panel(fu, user.kp(i), user_crops[min(i, len(user_crops) - 1)])
                R.draw_ghost(up2, rk, uk2, flip=mirrored, alpha=0.3) if rk is not None and uk2 is not None else None
                R.draw_skeleton(up2, uk2, status)
                also = [x for x in (ev.get("also") or []) if x.get("message")][:3]
                for x in also:  # aynı andaki diğer hatalı eklemler (daha ince)
                    if x.get("ref_angle") is not None and x["joint_id"] in FEATURE_BY_ID:
                        R.draw_correction(up2, uk2, FEATURE_BY_ID[x["joint_id"]], x["ref_angle"], scale=0.7)
                if feat_u is not None:
                    R.draw_correction(up2, uk2, feat_u, ev["ref_angle"])
                fz[0:up2.shape[0], ox:ox + up2.shape[1]] = up2
                rp2 = rp.copy()
                if feat_r is not None:
                    R.highlight_joint(rp2, rk, feat_r, R.C_OK)
                fz[0:rp2.shape[0], x_r:x_r + rp2.shape[1]] = rp2
                ft = []
                _chip(ft, fz, x_r + 12, 12, "REFERANS", R.C_REF)
                _chip(ft, fz, ox + 12, 12, "SEN", (255, 255, 255))
                # açıklama kartı
                cw = min(W - 40, 760)
                cx1 = (W - cw) // 2
                ap = R.anchor_point(uk2, feat_u) if (uk2 is not None and feat_u is not None) else None
                # kart hatalı eklemi kapatmasın: eklem alttaysa kart üste
                cy1 = 96 if (ap is not None and ap[1] > ph * 0.45) else ph - 190
                ch = 168 + 26 * len(also)
                if cy1 > 96:
                    cy1 = ph - 22 - ch
                R.rounded_rect(fz, (cx1, cy1), (cx1 + cw, cy1 + ch), (20, 14, 30), radius=16, alpha=0.9, border=R.C_BAD)
                head = f"HATA {ev['index']}/{len(events)}  ·  {ev['joint']}  ·  {ev['peak_t']:.1f}. saniye"
                ft.append((head, (cx1 + 22, cy1 + 16), _fit_text(head, cw - 44, 17), R.C_BAD, True))
                ft.append((ev["message"], (cx1 + 22, cy1 + 46), _fit_text(ev["message"], cw - 44, 30), (255, 255, 255), True))
                if ev.get("user_value") is not None:
                    line = f"Sende: {_val(ev['user_value'], ev.get('unit'))}   →   Referansta: {_val(ev['ref_value'], ev.get('unit'))}"
                    ft.append((line, (cx1 + 22, cy1 + 94), _fit_text(line, cw - 44, 22), R.C_REF, True))
                elif ev.get("user_angle") is not None:
                    if feat_u["kind"] == "lean":
                        line = f"Gövde eğimin: {int(round(ev['user_angle']))}°   →   Olması gereken: {int(round(ev['ref_angle']))}°"
                    else:
                        line = f"Senin açın: {int(round(ev['user_angle']))}°   →   Olması gereken: {int(round(ev['ref_angle']))}°"
                    ft.append((line, (cx1 + 22, cy1 + 94), _fit_text(line, cw - 44, 22), R.C_REF, True))
                for q, x in enumerate(also):
                    line = f"Ayrıca: {x['message']}"
                    if x.get("user_angle") is not None:
                        line += f"  ({int(round(x['user_angle']))}° → {int(round(x['ref_angle']))}°)"
                    elif x.get("user_value") is not None:
                        line += f"  ({_val(x['user_value'], x.get('unit'))} → {_val(x['ref_value'], x.get('unit'))})"
                    ft.append((line, (cx1 + 22, cy1 + 126 + 26 * q), _fit_text(line, cw - 44, 18), R.C_WARN, True))
                legend = ("Kırmızı: şu anki uzvun   ·   Mavi kesikli: olması gereken konum" if feat_u is not None
                          else "Değerler gövde boyuna göre oranlıdır (x = gövde boyu)")
                ft.append((legend, (cx1 + 22, cy1 + 130 + 26 * len(also)), _fit_text(legend, cw - 44, 15, False), (190, 190, 190), False))
                # alt bar
                cv2.rectangle(fz, (0, ph), (W, H), BAR_BG, -1)
                cv2.rectangle(fz, (0, ph), (7, H), R.C_BAD, -1)
                ft.append(("DURAKLATILDI" if pause_on_errors else "HATA ANI", (22, ph + 12), 15, R.C_BAD, True))
                ft.append(("Hatayı incele — video birazdan devam edecek" if pause_on_errors else ev["message"],
                           (22, ph + 36), 24, (255, 255, 255), True))
                timeline.draw(fz, 20, H - 34, i, ft)
                R.draw_texts(fz, ft)
                if pause_on_errors:
                    emit(fz, int(pause_sec * fps))
                k = events.index(ev)
                if snapshot_prefix:
                    path = f"{snapshot_prefix}_hata{ev['index']}.jpg"
                    snap = fz[0:ph]
                    s = 0.7
                    imwrite(path, cv2.resize(snap, (int(snap.shape[1] * s), int(snap.shape[0] * s)),
                                             interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])
                    snaps[k] = path

            if progress_cb and i % 5 == 0:
                progress_cb(i / n)

        emit(_summary_card(W, H, report), int(outro_sec * fps))
    finally:
        if kind == "ffmpeg":
            writer.close()
        else:
            writer.release()
    if progress_cb:
        progress_cb(1.0)
    while len(video_times) < n:
        video_times.append(video_times[-1] if video_times else 0.0)
    return video_times, snaps
