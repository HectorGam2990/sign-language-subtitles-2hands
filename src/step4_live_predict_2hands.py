import cv2
import numpy as np
import mediapipe as mp
import joblib
from collections import deque, Counter

MODEL_PATH = "models/sign_model_2hands.joblib"

model = joblib.load(MODEL_PATH)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("❌ No se pudo abrir la cámara.")
    raise SystemExit


def hand_to_vec(hand_landmarks) -> np.ndarray:
    pts = []
    for lm in hand_landmarks.landmark:
        pts.extend([lm.x, lm.y, lm.z])
    pts = np.array(pts, dtype=np.float32)
    wrist = pts[0:3]
    pts = pts - np.tile(wrist, 21)
    return pts


def two_hands_to_feature_vec(multi_hand_landmarks, multi_handedness) -> np.ndarray:
    zero63 = np.zeros(63, dtype=np.float32)

    left_vec = zero63
    right_vec = zero63

    if not multi_hand_landmarks:
        return np.zeros(126, dtype=np.float32)

    for hand_landmarks, handedness in zip(multi_hand_landmarks, multi_handedness):
        label = handedness.classification[0].label  # "Left" / "Right"
        vec = hand_to_vec(hand_landmarks)
        if label == "Left":
            left_vec = vec
        elif label == "Right":
            right_vec = vec

    return np.concatenate([left_vec, right_vec])


history = deque(maxlen=25)
stable_label = ""

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6,
) as hands:

    print("✅ Step 4 (2 manos) corriendo. ESC para salir.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("❌ No se pudo leer frame.")
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hl in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

            feat = two_hands_to_feature_vec(result.multi_hand_landmarks, result.multi_handedness)
            feat = feat.reshape(1, -1)

            pred_label = model.predict(feat)[0]
            history.append(pred_label)

            most_common = Counter(history).most_common(1)
            if most_common:
                stable_label = most_common[0][0]

        cv2.putText(frame, f"Detected: {stable_label}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)

        cv2.imshow("Step 4 (2 hands) - Live", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
print("✅ Cerrado.")
