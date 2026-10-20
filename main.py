import argparse
import cv2
import sys
from coach import MovementCoach
from config.exercises import EXERCISE_CONFIGS

def run_single_stream(source, coach):
    """
    Kullanıcı kamerası veya tek bir video üzerinde analiz çalıştırır.
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[HATA] Kaynak açılamadı: {source}")
        return

    window_name = "AI Spor & Hareket Koclugu"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    print("--------------------------------------------------")
    print("AI Hareket Koçu Başlatıldı!")
    print("Kısayollar:")
    print(" [1] Yoga - Savaşçı 2")
    print(" [2] Yoga - Ağaç Duruşu")
    print(" [3] Fitness - Squat")
    print(" [4] Basketbol - Şut Formu")
    print(" [5] Futbol - Şut Vuruşu")
    print(" [S] Sesli Bildirim Aç / Kapa")
    print(" [Q] veya [ESC] Çıkış")
    print("--------------------------------------------------")

    while True:
        ret, frame = cap.read()
        if not ret:
            # Video dosyası bittiyse başa sar
            if isinstance(source, str):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            else:
                break

        # Ayna etkisi (webcam ise yatay çevir)
        if source == 0 or source == "0":
            frame = cv2.flip(frame, 1)

        processed_frame, score, feedback = coach.process_frame(frame)
        cv2.imshow(window_name, processed_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key in [ord('1'), ord('2'), ord('3'), ord('4'), ord('5')]:
            idx = int(chr(key)) - 1
            coach.switch_exercise(idx)
        elif key == ord('s') or key == ord('S'):
            coach.toggle_voice()

    cap.release()
    cv2.destroyAllWindows()
    coach.cleanup()


def run_split_screen(video_path, webcam_id, coach):
    """
    Sol tarafta Eğitmen Videosu, Sağ tarafta Kullanıcı Kamerası + Canlı Analiz
    """
    cap_video = cv2.VideoCapture(video_path)
    cap_cam = cv2.VideoCapture(webcam_id)

    if not cap_video.isOpened():
        print(f"[HATA] Referans video açılamadı: {video_path}")
        return
    if not cap_cam.isOpened():
        print(f"[HATA] Kullanıcı kamerası açılamadı: {webcam_id}")
        return

    window_name = "AI Egitmen & Kullanici Yan Yana Karsilastirma"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1600, 720)

    target_h, target_w = 720, 640

    while True:
        ret_vid, frame_vid = cap_video.read()
        ret_cam, frame_cam = cap_cam.read()

        if not ret_vid:
            cap_video.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret_vid, frame_vid = cap_video.read()

        if not ret_cam:
            break

        frame_cam = cv2.flip(frame_cam, 1)

        # Kullanıcı karesini işle
        processed_cam, _, _ = coach.process_frame(frame_cam)

        # Eğitmen videosu üzerine etiket koy
        frame_vid = cv2.resize(frame_vid, (target_w, target_h))
        processed_cam = cv2.resize(processed_cam, (target_w, target_h))

        # Sol video başlığı
        cv2.rectangle(frame_vid, (0, 0), (target_w, 50), (30, 30, 30), -1)
        cv2.putText(frame_vid, "EGITMEN / REFERANS VIDEO", (20, 35),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 255), 2)

        # Yan yana birleştir (Horizontal Stack)
        combined = cv2.hconcat([frame_vid, processed_cam])
        cv2.imshow(window_name, combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key in [ord('1'), ord('2'), ord('3'), ord('4'), ord('5')]:
            idx = int(chr(key)) - 1
            coach.switch_exercise(idx)
        elif key == ord('s') or key == ord('S'):
            coach.toggle_voice()

    cap_video.release()
    cap_cam.release()
    cv2.destroyAllWindows()
    coach.cleanup()


def main():
    parser = argparse.ArgumentParser(description="AI Egzersiz ve Hareket Geri Bildirim Sistemi")
    parser.add_argument("--source", default="0", help="Webcam ID (0) veya video dosya yolu")
    parser.add_argument("--ref_video", default=None, help="İsteğe bağlı: Sol tarafta oynatılacak eğitmen videosu")
    parser.add_argument("--mode", default="yoga_warrior2", choices=list(EXERCISE_CONFIGS.keys()),
                        help="Başlangıç egzersizi")
    parser.add_argument("--no_voice", action="store_true", help="Sesli geri bildirimi devre dışı bırak")

    args = parser.parse_args()

    # Sayısal webcam id dönüşümü
    source = int(args.source) if args.source.isdigit() else args.source

    coach = MovementCoach(exercise_key=args.mode, enable_voice=not args.no_voice)

    if args.ref_video:
        webcam_id = source if isinstance(source, int) else 0
        run_split_screen(args.ref_video, webcam_id, coach)
    else:
        run_single_stream(source, coach)


if __name__ == "__main__":
    main()
