import cv2, mediapipe as mp
import numpy as np, os, sys
from pathlib import Path

mp_hands = mp.solutions.hands

def process_video(video_path, label, out_dir="data/landmarks"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
    frames = 0
    samples = []
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(frame_rgb)
        if res.multi_hand_landmarks:
            lm = res.multi_hand_landmarks[0]
            arr = []
            for p in lm.landmark:
                arr.extend([p.x, p.y, p.z])
            samples.append(arr)
        frames += 1
    cap.release()
    hands.close()
    if len(samples)==0:
        print("Nenhum landmark encontrado.")
        return
    samples = np.array(samples)  # shape (N,63)
    out_file = out_dir / f"{label}__{Path(video_path).stem}.npz"
    np.savez_compressed(out_file, X=samples)
    print(f"Salvo {len(samples)} amostras em {out_file}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: python extract_landmarks_from_video.py path/to/video.mp4 label_name")
        sys.exit(1)
    process_video(sys.argv[1], sys.argv[2])
