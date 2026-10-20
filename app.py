import os
import cv2
import time
import webbrowser
from flask import Flask, render_template, Response, jsonify, request
from coach import MovementCoach
from config.exercises import EXERCISE_CONFIGS

app = Flask(__name__)

# Koç ve Durum Nesnesi
coach = MovementCoach(exercise_key="yoga_warrior2", enable_voice=True)

camera = None
latest_status = {
    "score": 0,
    "feedback": "Kamera başlatılıyor...",
    "joints": []
}

def get_camera():
    global camera
    if camera is None or not camera.isOpened():
        # Windows DirectShow backend ile hızlı ve donmasız açılış
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera = cv2.VideoCapture(0)
    return camera

def generate_frames():
    global latest_status
    cam = get_camera()

    while True:
        if cam and cam.isOpened():
            success, frame = cam.read()
            if not success:
                time.sleep(0.05)
                continue
            frame = cv2.flip(frame, 1)
        else:
            # Kamera bulunamazsa bilgilendirme ekranı üret
            import numpy as np
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            cv2.putText(frame, "Webcam Baglantisi Bekleniyor...", (350, 360),
                        cv2.FONT_HERSHEY_DUPLEX, 1, (200, 200, 200), 2)

        # Görüntüyü analiz et ve HUD çiz
        processed_frame, score, feedback = coach.process_frame(frame)
        
        # Web arayüzü için son analizi kaydet
        latest_status["score"] = score
        latest_status["feedback"] = feedback
        
        # Evaluator son sonuçlarını al
        _, joint_results, _ = coach.evaluator.evaluate(
            coach.detector.find_pose(frame)[0],
            frame.shape[1],
            frame.shape[0]
        )
        latest_status["joints"] = joint_results

        # JPEG formatına sıkıştırıp MJPEG stream olarak gönder
        ret, buffer = cv2.imencode('.jpg', processed_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ret:
            continue
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/status')
def api_status():
    return jsonify({
        "score": latest_status["score"],
        "feedback": latest_status["feedback"],
        "exercise": EXERCISE_CONFIGS[coach.current_key]["name"],
        "joints": latest_status.get("joints", []),
        "voice_enabled": coach.sound_manager.enabled
    })

@app.route('/api/set_exercise')
def api_set_exercise():
    key = request.args.get('key', 'yoga_warrior2')
    coach.switch_exercise(key)
    return jsonify({"status": "ok", "active_exercise": key})

@app.route('/api/toggle_voice')
def api_toggle_voice():
    is_enabled = coach.toggle_voice()
    return jsonify({"voice_enabled": is_enabled})

if __name__ == '__main__':
    port = 5000
    url = f"http://127.0.0.1:{port}"
    print(f"\n=======================================================")
    print(f"🚀 AI Pose Coach Web Arayüzü Başlatıldı!")
    print(f"👉 Tarayıcınızda açılıyor: {url}")
    print(f"=======================================================\n")
    
    # Tarayıcıyı otomatik aç
    webbrowser.open(url)
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)
