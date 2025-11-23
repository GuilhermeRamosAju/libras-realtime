import cv2, mediapipe as mp, numpy as np, os, sys
from pathlib import Path

mp_hands = mp.solutions.hands

def live_capture(label, out_dir="data/landmarks"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(0)
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
    collected = []
    print("Pressione 's' para salvar frame atual, 'q' para sair.")
    while True:
        ret, frame = cap.read()
        if not ret: break
        img = cv2.flip(frame, 1)
        res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if res.multi_hand_landmarks:
            for lm in res.multi_hand_landmarks:
                for p in lm.landmark:
                    cv2.circle(img, (int(p.x*img.shape[1]), int(p.y*img.shape[0])), 3, (0,255,0), -1)
        cv2.putText(img, f"Label: {label}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)
        cv2.imshow("Live capture", img)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('s'):
            
            if res.multi_hand_landmarks:
                lm = res.multi_hand_landmarks[0]
                arr = []
                for p in lm.landmark:
                    arr.extend([p.x, p.y, p.z])
                collected.append(arr)
                print("Salvo frame. total:", len(collected))
            else:
                print("Não detectou mão.")
        elif k == ord('q'):
            break
    cap.release(); cv2.destroyAllWindows()
    if collected:
        import numpy as np
        arr = np.array(collected)
        out = out_dir / f"{label}__live.npz"
        np.savez_compressed(out, X=arr)
        print("Arquivo salvo:", out)
    else:
        print("Nada coletado.")

if __name__=="__main__":
    if len(sys.argv) < 2:
        print("usage: python live_capture_label.py label_name")
        exit(1)
    live_capture(sys.argv[1])
