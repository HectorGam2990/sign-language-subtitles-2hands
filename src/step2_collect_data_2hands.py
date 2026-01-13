import os
import csv
import cv2
import numpy as np
import mediapipe as mp

LABELS = [
    "REST",
    "HOLA",
    "YO",
    "TU",
    "QUIERO",
    "SI",
    "NO",
    "AYUDA",
    "PORFAVOR",
    "GRACIAS",
    "ADIOS",
]

OUT_CSV = "data/signs_2hands.csv"
os.makedirs("data", exist_ok=True)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise SystemExit("No se pudo abrir la cámara.")


def hand_vec(hand_landmarks) -> np.ndarray:
    pts = []
    for lm in hand_landmarks.landmark:
        pts.extend([lm.x, lm.y, lm.z])
    pts = np.array(pts, dtype=np.float32)
    wrist = pts[0:3]
    return pts - np.tile(wrist, 21)


def vec_2hands(multi_landmarks, multi_handedness) -> np.ndarray:
    zero = np.zeros(63, dtype=np.float32)
    left, right = zero, zero

    if not multi_landmarks:
        return np.zeros(126, dtype=np.float32)

    for hl, hd in zip(multi_landmarks, multi_handedness):
        lr = hd.classification[0].label  # "Left" / "Right"
        v = hand_vec(hl)
        if lr == "Left":
            left = v
        elif lr == "Right":
            right = v

    return np.concatenate([left, right])


file_exists = os.path.exists(OUT_CSV)
f = open(OUT_CSV, "a", newline="", encoding="utf-8")
writer = csv.writer(f)

if not file_exists:
    writer.writerow(["label"] + [f"f{i}" for i in range(126)])

idx = 0
collecting = False

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
) as hands:
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        label = LABELS[idx]
        status = "REC" if collecting else "IDLE"

        cv2.putText(frame, f"Label: {label}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Status: {status} | C=rec | N=next | ESC=exit", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if result.multi_hand_landmarks:
            for hl in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

            feat = vec_2hands(result.multi_hand_landmarks, result.multi_handedness)
            if collecting:
                writer.writerow([label] + feat.tolist())

        cv2.imshow("Step 2 - Collect (2 hands)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key in (ord("c"), ord("C")):
            collecting = not collecting
        if key in (ord("n"), ord("N")):
            idx = (idx + 1) % len(LABELS)

f.close()
cap.release()
cv2.destroyAllWindows()
