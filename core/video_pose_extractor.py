import cv2
import json
from core.pose_detector import PoseDetector
from core.geometry import calculate_angle

CRITICAL_JOINTS = {
    "left_elbow": ["LEFT_SHOULDER", "LEFT_ELBOW", "LEFT_WRIST"],
    "right_elbow": ["RIGHT_SHOULDER", "RIGHT_ELBOW", "RIGHT_WRIST"],
    "left_shoulder": ["LEFT_HIP", "LEFT_SHOULDER", "LEFT_ELBOW"],
    "right_shoulder": ["RIGHT_HIP", "RIGHT_SHOULDER", "RIGHT_ELBOW"],
    "left_knee": ["LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE"],
    "right_knee": ["RIGHT_HIP", "RIGHT_KNEE", "RIGHT_ANKLE"],
    "left_hip": ["LEFT_SHOULDER", "LEFT_HIP", "LEFT_KNEE"],
    "right_hip": ["RIGHT_SHOULDER", "RIGHT_HIP", "RIGHT_KNEE"]
}

def extract_reference_angles(video_path, output_json=None, sample_fps=10):
    """
    Eğitmen/referans videosunu tarar ve zamana bağlı olarak tüm kritik eklem açılarını çıkarıp kaydeder.
    Bu sayede manuel kural yazmaya gerek kalmadan herhangi bir eğitmen videosu baz alınabilir.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Video açılamadı: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval = max(1, int(video_fps / sample_fps))

    detector = PoseDetector()
    
    sequence_data = {
        "video_path": video_path,
        "sample_fps": sample_fps,
        "frames": []
    }

    frame_idx = 0
    print(f"[VideoExtractor] '{video_path}' analiz ediliyor...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            h, w, _ = frame.shape
            landmarks_dict, _ = detector.find_pose(frame)
            
            frame_angles = {}
            if landmarks_dict:
                for joint_name, pts in CRITICAL_JOINTS.items():
                    if all(p in landmarks_dict for p in pts):
                        pts_coords = [(landmarks_dict[p][0] * w, landmarks_dict[p][1] * h) for p in pts]
                        angle = calculate_angle(pts_coords[0], pts_coords[1], pts_coords[2])
                        frame_angles[joint_name] = round(angle, 1)

            sequence_data["frames"].append({
                "frame_idx": frame_idx,
                "timestamp_sec": round(frame_idx / video_fps, 2),
                "angles": frame_angles
            })

        frame_idx += 1

    cap.release()
    detector.close()

    if output_json:
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(sequence_data, f, indent=2, ensure_ascii=False)
        print(f"[VideoExtractor] Referans açılar kaydedildi: {output_json}")

    return sequence_data
