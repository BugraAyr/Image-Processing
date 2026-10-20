from core.geometry import calculate_angle

class PoseEvaluator:
    """
    Eklem açılarını hesaplayıp aktif egzersiz kurallarına göre değerlendiren motor.
    """
    def __init__(self, exercise_config):
        self.config = exercise_config
        self.rules = exercise_config.get("rules", [])

    def update_exercise(self, new_config):
        self.config = new_config
        self.rules = new_config.get("rules", [])

    def evaluate(self, landmarks_dict, img_w, img_h):
        """
        landmarks_dict: {"LEFT_SHOULDER": (x, y, z, vis), ...}
        Returns:
            overall_score: 0 ile 100 arası form puanı
            joint_results: Her kural için detaylı analiz (açı, hedef, durum, uyarı, renk)
            primary_feedback: En kritik düzeltme tavsiyesi
        """
        if not landmarks_dict:
            return 0, [], "Kamerada vücut tespit edilemedi!"

        joint_results = []
        correct_count = 0
        total_rules = len(self.rules)
        critical_feedback = None
        max_error = 0

        for rule in self.rules:
            pt_names = rule["points"]
            # Noktaların tespit edilip edilmediğini kontrol et
            if not all(p in landmarks_dict for p in pt_names):
                continue

            # Görünürlük (visibility) kontrolü
            visibilities = [landmarks_dict[p][3] for p in pt_names]
            if min(visibilities) < 0.45:
                # Nokta kamerada net görünmüyor
                continue

            pts_2d = [(landmarks_dict[p][0] * img_w, landmarks_dict[p][1] * img_h) for p in pt_names]
            angle = calculate_angle(pts_2d[0], pts_2d[1], pts_2d[2])
            
            target = rule["target_angle"]
            tol = rule["tolerance"]
            diff = angle - target
            abs_diff = abs(diff)

            # Durum değerlendirmesi
            if abs_diff <= tol:
                status = "CORRECT"
                color = (0, 220, 0) # Yeşil (BGR)
                message = "Dogru pozisyon"
                correct_count += 1
            elif diff < 0:
                status = "LOW"
                color = (0, 0, 255) # Kırmızı
                message = rule.get("warn_low", "Açıyı genişlet!")
                if abs_diff > max_error:
                    max_error = abs_diff
                    critical_feedback = message
            else:
                status = "HIGH"
                color = (0, 0, 255) # Kırmızı
                message = rule.get("warn_high", "Açıyı daralt!")
                if abs_diff > max_error:
                    max_error = abs_diff
                    critical_feedback = message

            # Orta eklem koordinatını (ekranda çizim için) al
            mid_pt = (int(pts_2d[1][0]), int(pts_2d[1][1]))

            joint_results.append({
                "id": rule["id"],
                "label": rule["label"],
                "current_angle": round(angle, 1),
                "target_angle": target,
                "tolerance": tol,
                "diff": round(diff, 1),
                "status": status,
                "color": color,
                "message": message,
                "mid_point": mid_pt
            })

        if total_rules > 0:
            score = int((correct_count / total_rules) * 100)
        else:
            score = 100

        if not critical_feedback:
            primary_feedback = "Harika form! Duruşunu koru."
        else:
            primary_feedback = critical_feedback

        return score, joint_results, primary_feedback
