import cv2
import numpy as np

def draw_hud(frame, exercise_name, score, joint_results, feedback_msg, voice_enabled=True):
    """
    Kamera görüntüsü üzerine şık ve bilgilendirici bir arayüz (HUD) çizer.
    """
    h, w, _ = frame.shape
    overlay = frame.copy()

    # --- 1. Üst Bilgi Barı (Yarı Saydam Siyah Zemin) ---
    cv2.rectangle(overlay, (0, 0), (w, 85), (20, 20, 20), -1)
    
    # Egzersiz Başlığı
    cv2.putText(overlay, f"MOD: {exercise_name.upper()}", (20, 35),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2)
    
    # Kontrol Kısayolları
    sound_status = "ACIK" if voice_enabled else "KAPALI"
    cv2.putText(overlay, f"[1-5]: Mod Degistir | [S]: Ses ({sound_status}) | [Q]: Cikis", 
                (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    # Form / Doğruluk Skoru Kartı
    if score >= 80:
        score_color = (0, 200, 0) # Yeşil
    elif score >= 50:
        score_color = (0, 180, 255) # Sarı / Turuncu
    else:
        score_color = (0, 0, 255) # Kırmızı

    cv2.rectangle(overlay, (w - 200, 10), (w - 15, 75), (40, 40, 40), -1)
    cv2.rectangle(overlay, (w - 200, 10), (w - 15, 75), score_color, 2)
    cv2.putText(overlay, f"SKOR: %{score}", (w - 185, 52),
                cv2.FONT_HERSHEY_DUPLEX, 0.85, score_color, 2)

    # --- 2. Sol Detay Paneli (Eklem Açıları Listesi) ---
    panel_y_start = 105
    panel_h = max(120, len(joint_results) * 32 + 30)
    cv2.rectangle(overlay, (15, panel_y_start), (310, panel_y_start + panel_h), (25, 25, 25), -1)
    cv2.rectangle(overlay, (15, panel_y_start), (310, panel_y_start + panel_h), (70, 70, 70), 1)
    
    cv2.putText(overlay, "EKLEM ANALIZI", (25, panel_y_start + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 2)
    
    for idx, jr in enumerate(joint_results):
        y_pos = panel_y_start + 55 + (idx * 30)
        status_symbol = "[OK]" if jr["status"] == "CORRECT" else "[!]"
        text = f"{jr['label']}: {int(jr['current_angle'])} deg (Hedef: {jr['target_angle']} deg)"
        cv2.putText(overlay, f"{status_symbol} {text}", (25, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, jr["color"], 1, cv2.LINE_AA)

    # --- 3. Alt Koç Geri Bildirim Barı (Feedback Banner) ---
    cv2.rectangle(overlay, (0, h - 70), (w, h), (20, 20, 20), -1)
    banner_border_color = (0, 200, 0) if score >= 80 else (0, 0, 255)
    cv2.line(overlay, (0, h - 70), (w, h - 70), banner_border_color, 3)

    cv2.putText(overlay, "KOC GERI BILDIRIMI:", (20, h - 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1)
    
    cv2.putText(overlay, feedback_msg, (20, h - 15),
                cv2.FONT_HERSHEY_DUPLEX, 0.75, (0, 255, 255), 2)

    # Saydamlık birleştirme (Alpha blending)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    # --- 4. Vücut Üzerindeki Eklem Daireleri ve Açı Etiketleri (Tam Netlik İçin Son Katman) ---
    for jr in joint_results:
        mid_pt = jr["mid_point"]
        if mid_pt[0] > 0 and mid_pt[1] > 0:
            # Daire çiz
            cv2.circle(frame, mid_pt, 8, jr["color"], -1)
            cv2.circle(frame, mid_pt, 11, (255, 255, 255), 2)
            # Açı değerini eklem yanına yaz
            angle_str = f"{int(jr['current_angle'])} deg"
            cv2.putText(frame, angle_str, (mid_pt[0] + 12, mid_pt[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(frame, angle_str, (mid_pt[0] + 12, mid_pt[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, jr["color"], 1)

    return frame
