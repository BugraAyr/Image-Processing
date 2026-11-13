"""
AI Hareket Koçu - komut satırı

Örnekler:
  # 1) Video ile video karşılaştırma (rapor + yan yana karşılaştırma videosu üretir)
  python main.py --ref orijinal.mp4 --user test.mp4

  # 2) Canlı kamera ile karşılaştırma (OpenCV penceresi + sesli uyarı)
  python main.py --ref orijinal.mp4 --camera 0

  # 3) Canlı modu bir video ile dene (kamera yerine video oynatılır)
  python main.py --ref orijinal.mp4 --user test.mp4 --live

  # 4) Eski kural tabanlı mod (referans video olmadan, sabit açı kuralları)
  python main.py --mode fitness_squat

Web arayüzü için:  python app.py
"""
import argparse
import os
import sys

import cv2
import numpy as np


def run_offline(args):
    from core.offline import analyze_videos

    def cb(stage, p):
        bar = "#" * int(p * 30)
        sys.stdout.write(f"\r{stage:<42} [{bar:<30}] {int(p * 100):3d}%")
        sys.stdout.flush()

    rep = analyze_videos(args.ref, args.user, "results", "cache", cb, mirror=args.mirror,
                         strictness=args.level, slow=args.slow, pause_on_errors=not args.no_pause, focus=args.focus,
                         quality=args.quality)
    print("\n")
    print("=" * 60)
    print(f" SONUÇ: %{rep['overall_score']}  ->  {rep['verdict']}")
    print(f" {rep['verdict_desc']}")
    print(f" Poz: %{rep['pose_score']}   Zamanlama: %{rep['timing_score']}   "
          f"Hareket genliği: %{rep['range_of_motion']}   Ayna: {rep['mirrored']}")
    if rep.get("detail_score") is not None:
        print(f" Duruş ve konum: %{rep['detail_score']}")
    print(f" Tempo: {rep['tempo']['message']}")
    if rep.get("measures"):
        print("-" * 60)
        for m in rep["measures"]:
            val = m["note"] if m["status"] == "na" else f"sen {m['user']} / referans {m['ref']} {m['unit']}".rstrip()
            print(f"  {m['label']:<46} {val}" + (f"  -> {m['note']}" if m["note"] and m["status"] != "na" else ""))
    if len(rep.get("reps") or []) > 1:
        print("-" * 60)
        for r in rep["reps"]:
            star = " *" if r["index"] == rep.get("best_rep") else ""
            print(f"  Tekrar {r['index']}{star}: {r['start']:.1f}-{r['end']:.1f} sn  %{r['score']}  {r['top_issue'] or ''}")
    print("-" * 60)
    for p in rep["phases"]:
        print(f"  {p['name']:<12} %{p['score']}   {p['top_issue'] or ''}")
    print("-" * 60)
    if rep["tips"]:
        print(" Düzeltmeler:")
        for t in rep["tips"]:
            print(f"   • {t}")
    for e in rep["events"]:
        print(f"   [{e['start']:.1f}s - {e['end']:.1f}s] {e['message']}")
    print("=" * 60)
    if rep.get("video"):
        print(f" Karşılaştırma videosu: results/{rep['video']}")
    if rep.get("csv"):
        print(f" Açı tablosu (Excel): results/{rep['csv']}")
    print(f" Rapor: results/{rep['report_file']}")


def run_live(args, source):
    from core.live import LiveSession
    from core.sound_alerts import SoundAlertManager
    from ui import render as R

    voice = SoundAlertManager(cooldown_seconds=3.0, enabled=not args.no_voice)
    s = LiveSession(args.ref, source, speed=args.speed, mirror=args.mirror, loop=True, cache_dir="cache",
                    strictness=args.level, focus=args.focus, results_dir="results")
    s.start()
    win = "AI Hareket Kocu - Referans | Sen"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 760)
    last_fid, last_alert = -1, 0
    print("Çıkmak için Q / ESC, sesi açıp kapatmak için S")
    while True:
        st = s.status()
        fid, rj, uj = s.frames()
        if st["phase"] in ("error",):
            print("Hata:", st.get("error"))
            break
        if rj is None or uj is None:
            img = np.full((540, 900, 3), (23, 16, 11), np.uint8)
            R.draw_texts(img, [(st.get("message") or "Hazırlanıyor...", (30, 250), 26, (255, 255, 255), True),
                               (f"%{int(st.get('progress', 0) * 100)}", (30, 290), 20, (180, 180, 180), False)])
        elif fid != last_fid:
            last_fid = fid
            a = cv2.imdecode(np.frombuffer(rj, np.uint8), cv2.IMREAD_COLOR)
            b = cv2.imdecode(np.frombuffer(uj, np.uint8), cv2.IMREAD_COLOR)
            gap = np.full((a.shape[0], 8, 3), (23, 16, 11), np.uint8)
            top = cv2.hconcat([a, gap, b])
            bar = np.full((90, top.shape[1], 3), (30, 23, 17), np.uint8)
            lvl = st.get("level") or "ok"
            col = {"ok": R.C_OK, "warn": R.C_WARN, "bad": R.C_BAD}.get(lvl, R.C_OK)
            cv2.rectangle(bar, (0, 0), (6, 90), col, -1)
            sc = st.get("score")
            msg = f"Hazırlan: {st['countdown']}" if st.get("countdown") else (st.get("feedback") or "")
            R.draw_texts(bar, [
                (f"Uyum: %{int(sc)}" if sc is not None else "Uyum: --", (18, 8), 18, R.score_color(sc), True),
                (msg, (18, 40), 24, (255, 255, 255), True),
            ])
            img = cv2.vconcat([top, bar])
            if st.get("alert_id") and st["alert_id"] != last_alert:
                last_alert = st["alert_id"]
                voice.speak(st.get("alert_text") or "")
        else:
            img = None
        if img is not None:
            cv2.imshow(win, img)
        k = cv2.waitKey(15) & 0xFF
        if k in (ord("q"), 27):
            break
        if k in (ord("s"), ord("S")):
            voice.enabled = not voice.enabled
            print("Ses:", "açık" if voice.enabled else "kapalı")
        if st["phase"] == "finished":
            break
    s.stop()
    cv2.destroyAllWindows()
    summ = s.status().get("summary")
    if summ:
        print(f"\nOrtalama uyum: %{summ['average']}  |  Tekrarlar: {[r['score'] for r in summ['reps']]}")
        for i in summ["top_issues"]:
            print(f"  • {i['message']} ({i['count']})")


def run_legacy(args):
    """Referans videosuz, config/exercises.py içindeki sabit açı kurallarıyla çalışan eski mod."""
    from coach import MovementCoach
    source = int(args.source) if str(args.source).isdigit() else args.source
    coach = MovementCoach(exercise_key=args.mode, enable_voice=not args.no_voice)
    cap = cv2.VideoCapture(source)
    while True:
        ok, frame = cap.read()
        if not ok:
            if isinstance(source, str):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break
        if isinstance(source, int):
            frame = cv2.flip(frame, 1)
        out, _, _ = coach.process_frame(frame)
        cv2.imshow("AI Hareket Kocu (kural modu)", out)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k in [ord(str(i)) for i in range(1, 6)]:
            coach.switch_exercise(int(chr(k)) - 1)
        if k in (ord("s"), ord("S")):
            coach.toggle_voice()
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Referans videoya göre hareket doğruluğu analizi")
    ap.add_argument("--ref", help="Referans (orijinal / eğitmen) video")
    ap.add_argument("--user", help="Karşılaştırılacak kullanıcı videosu")
    ap.add_argument("--camera", type=int, default=None, help="Canlı mod için kamera numarası (örn. 0)")
    ap.add_argument("--live", action="store_true", help="--user videosunu canlı modda (kamera gibi) oynat")
    ap.add_argument("--speed", type=float, default=1.0, help="Canlı modda referans hızı (0.5, 0.75, 1)")
    ap.add_argument("--mirror", default="auto", choices=["auto", "on", "off"], help="Ayna modu")
    ap.add_argument("--no_voice", action="store_true", help="Sesli uyarıyı kapat")
    ap.add_argument("--level", default="normal", choices=["easy", "normal", "hard"],
                    help="Değerlendirme katılığı: easy (başlangıç) / normal / hard (ileri)")
    ap.add_argument("--focus", default="full", choices=["full", "upper", "lower"],
                    help="Değerlendirilecek bölge: full (tüm vücut) / upper (kollar+gövde) / lower (bacaklar+gövde)")
    ap.add_argument("--quality", default="fast", choices=["fast", "accurate"],
                    help="Tespit modeli: fast (yolov8n) / accurate (yolov8s; daha kararlı, ~2,5 kat yavaş)")
    ap.add_argument("--slow", type=float, default=0.5, help="Karşılaştırma videosu hızı (0.25 / 0.5 / 1)")
    ap.add_argument("--no_pause", action="store_true", help="Karşılaştırma videosu hata anlarında durmasın")
    ap.add_argument("--mode", default=None, help="Eski kural tabanlı mod (örn. fitness_squat)")
    ap.add_argument("--source", default="0", help="Eski mod için kaynak")
    args = ap.parse_args()

    if args.mode:
        return run_legacy(args)
    if not args.ref:
        ap.print_help()
        print("\nİpucu: web arayüzü için 'python app.py' çalıştırın.")
        return
    if not os.path.exists(args.ref):
        sys.exit(f"Referans video bulunamadı: {args.ref}")
    if args.camera is not None:
        return run_live(args, args.camera)
    if args.user and args.live:
        return run_live(args, args.user)
    if args.user:
        return run_offline(args)
    return run_live(args, 0)


if __name__ == "__main__":
    main()
