"""
STEP 4 - PREDICCIÓN EN VIVO

Objetivo:
- Abrir cámara
- Detectar landmarks con MediaPipe
- Convertir landmarks a vector (63 features) EXACTAMENTE igual que en Step 2
- Cargar el modelo entrenado (joblib)
- Predecir palabra en tiempo real
- Mostrarla en la pantalla

Extra:
- "Suavizado" por voto: guardamos las últimas N predicciones
  y mostramos la que más se repite. Esto reduce saltos.
"""

import cv2
import numpy as np
import mediapipe as mp
import joblib
from collections import deque, Counter

MODEL_PATH = "models/sign_model.joblib"

# ---------------------------
# 1) Cargar modelo entrenado
# ---------------------------
# Esto es "leer desde disco" el modelo que guardaste en Step 3
model = joblib.load(MODEL_PATH)

# ---------------------------
# 2) Configurar MediaPipe
# ---------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# ---------------------------
# 3) Cámara
# ---------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("❌ No se pudo abrir la cámara.")
    raise SystemExit


def landmarks_to_feature_vec(hand_landmarks):
    """
    MISMA FUNCIÓN que en Step 2.
    Esto es importante: si cambias la forma de crear features,
    el modelo ya no entiende los datos.
    """
    pts = []
    for lm in hand_landmarks.landmark:
        pts.extend([lm.x, lm.y, lm.z])

    pts = np.array(pts, dtype=np.float32)

    # Normalización por muñeca (landmark 0)
    wrist = pts[0:3]
    pts = pts - np.tile(wrist, 21)

    return pts


# ---------------------------
# 4) Suavizado por voto
# ---------------------------
# Guardamos las últimas 15 predicciones
history = deque(maxlen=15)

# Esto guarda la última palabra "estable" para mostrar aunque no detecte mano
stable_label = ""


with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
) as hands:

    print("✅ Step 4 corriendo. ESC para salir.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("❌ No se pudo leer frame.")
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        result = hands.process(rgb)

        # Si hay mano detectada:
        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]

            # Dibujo de landmarks (visual)
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            # Crear features
            feat = landmarks_to_feature_vec(hand).reshape(1, -1)

            # Predicción del modelo (devuelve label)
            pred_label = model.predict(feat)[0]

            # Guardamos en historial
            history.append(pred_label)

            # Voto mayoritario: el label más repetido en los últimos N frames
            most_common = Counter(history).most_common(1)
            if most_common:
                stable_label = most_common[0][0]

        # Mostrar texto
        cv2.putText(frame, f"Detected: {stable_label}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)

        cv2.imshow("Step 4 - Live Prediction", frame)

        # ESC para salir
        if cv2.waitKey(1) & 0xFF == 27:
            break


cap.release()
cv2.destroyAllWindows()
print("✅ Cerrado.")
