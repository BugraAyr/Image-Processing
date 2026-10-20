from core.pose_detector import PoseDetector
from core.evaluator import PoseEvaluator
from core.sound_alerts import SoundAlertManager
from ui.overlay import draw_hud
from config.exercises import EXERCISE_CONFIGS

class MovementCoach:
    """
    Kullanıcının vücut duruşunu analiz eden, kurallarla kıyaslayan,
    arayüzü çizen ve sesli uyarıları yöneten ana kontrolcü.
    """
    def __init__(self, exercise_key="yoga_warrior2", enable_voice=True):
        self.available_exercises = list(EXERCISE_CONFIGS.keys())
        self.current_key = exercise_key if exercise_key in EXERCISE_CONFIGS else self.available_exercises[0]
        
        self.detector = PoseDetector()
        self.evaluator = PoseEvaluator(EXERCISE_CONFIGS[self.current_key])
        self.sound_manager = SoundAlertManager(cooldown_seconds=4.0, enabled=enable_voice)

    def switch_exercise(self, key_or_index):
        if isinstance(key_or_index, int):
            if 0 <= key_or_index < len(self.available_exercises):
                self.current_key = self.available_exercises[key_or_index]
        elif key_or_index in EXERCISE_CONFIGS:
            self.current_key = key_or_index

        self.evaluator.update_exercise(EXERCISE_CONFIGS[self.current_key])
        print(f"[MovementCoach] Aktif Mod: {EXERCISE_CONFIGS[self.current_key]['name']}")

    def toggle_voice(self):
        self.sound_manager.enabled = not self.sound_manager.enabled
        status = "Açık" if self.sound_manager.enabled else "Kapalı"
        print(f"[MovementCoach] Sesli Geri Bildirim: {status}")
        return self.sound_manager.enabled

    def process_frame(self, frame):
        """
        Bir video karesini işler:
        1. Pose tespiti
        2. İskelet çizimi
        3. Açı ve kural değerlendirmesi
        4. Sesli uyarı tetikleme (hatalıysa)
        5. HUD görselleştirme
        """
        h, w, _ = frame.shape
        landmarks_dict, raw_landmarks = self.detector.find_pose(frame)

        if raw_landmarks is not None:
            self.detector.draw_skeleton(frame, raw_landmarks)
            score, joint_results, feedback = self.evaluator.evaluate(landmarks_dict, w, h)
            
            # Hatalıysa ve skor düşükse sesli geri bildirim ver
            if score < 75 and feedback and "Harika" not in feedback and "tespit edilemedi" not in feedback:
                self.sound_manager.speak(feedback)
        else:
            score = 0
            joint_results = []
            feedback = "Kameraya gecin ve vucudunuzu gosterin..."

        current_name = EXERCISE_CONFIGS[self.current_key]["name"]
        frame = draw_hud(
            frame,
            current_name,
            score,
            joint_results,
            feedback,
            voice_enabled=self.sound_manager.enabled
        )

        return frame, score, feedback

    def cleanup(self):
        self.detector.close()
