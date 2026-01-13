import cv2
import numpy as np
import mediapipe as mp
import joblib
import time
from collections import deque, Counter

MODEL_PATH = "models/sign_model_2hands.joblib"
model = joblib.load(MODEL_PATH)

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
        lr = hd.classification[0].label
        v = hand_vec(hl)
        if lr == "Left":
            left = v
        elif lr == "Right":
            right = v

    return np.concatenate([left, right])


history = deque(maxlen=25)
stable = "REST"

sentence = []
last_word = ""
stable_since = None
last_commit = 0.0

commit_hold = 0.9
cooldown = 1.0
min_conf = 0.60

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
        now = time.time()

        raw = "REST"
        conf = 0.0

        if result.multi_hand_landmarks:
            for hl in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

            feat = vec_2hands(result.multi_hand_landmarks, result.multi_handedness).reshape(1, -1)

            raw = model.predict(feat)[0]
            probs = model.predict_proba(feat)[0]
            conf = float(np.max(probs))

            if conf < min_conf:
                raw = "REST"

            history.append(raw)
            new_stable = Counter(history).most_common(1)[0][0]

            if new_stable != stable:
                stable = new_stable
                stable_since = now
            else:
                if stable_since is None:
                    stable_since = now

                if stable != "REST":
                    held = now - stable_since
                    cooled = (now - last_commit) >= cooldown
                    if held >= commit_hold and cooled and stable != last_word:
                        sentence.append(stable)
                        last_word = stable
                        last_commit = now
                        stable_since = now

        subtitle = " ".join(sentence)

        cv2.putText(frame, f"Raw: {raw} ({conf:.2f})", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"Stable: {stable}", (20, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
        cv2.putText(frame, f"Subtitle: {subtitle}", (20, 135),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
        cv2.putText(frame, "ESC exit | U undo | R reset | Enter print", (20, 175),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        cv2.imshow("Subtitles (2 hands)", frame)

        key = cv2.waitKeyEx(1)
        if key == 27:
            break
        if key in (ord("u"), ord("U")):
            if sentence:
                sentence.pop()
                last_word = sentence[-1] if sentence else ""
                last_commit = time.time()
        if key in (ord("r"), ord("R")):
            sentence = []
            last_word = ""
            last_commit = 0.0
        if key in (13, 10):
            print("FRASE:", " ".join(sentence))

cap.release()
cv2.destroyAllWindows()
