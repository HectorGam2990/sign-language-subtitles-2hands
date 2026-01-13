"""
STEP 2 - RECOLECTAR DATOS (DATASET)

Objetivo:
- Abrir la cámara
- Detectar la mano con MediaPipe
- Convertir los landmarks (21 puntos) en números (features)
- Guardar esos números en un CSV junto con la etiqueta (palabra)

Esto crea tu dataset para entrenar el modelo en el Step 3.
"""

import os          # Librería estándar: manejar rutas/carpetas
import csv         # Librería estándar: escribir archivos CSV
import cv2         # API externa (OpenCV): cámara y ventana
import numpy as np # API externa: matemáticas con arreglos/vectores
import mediapipe as mp  # API externa: detección de mano (landmarks)


# ---------------------------
# 1) DEFINE TUS "CLASES"
# ---------------------------
# Esto NO lo inventa la computadora. Tú defines las palabras a reconocer.
# Empieza con pocas para que sea fácil entrenar y funcione.
LABELS = ["HOLA", "GRACIAS", "SI", "NO"]

# Dónde se guardará el dataset (tabla)
OUT_CSV = "data/signs.csv"

# Crea la carpeta data si no existe
os.makedirs("data", exist_ok=True)


# ---------------------------
# 2) CONFIGURA MEDIAPIPE HANDS
# ---------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


# ---------------------------
# 3) ABRE CÁMARA CON OPENCV
# ---------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # CAP_DSHOW ayuda mucho en Windows

# Verificación rápida: si la cámara no abre, avisamos y salimos
if not cap.isOpened():
    print("❌ No se pudo abrir la cámara (index 0).")
    print("Tip: cierra Zoom/Teams/Discord/OBS o cambia a VideoCapture(1).")
    raise SystemExit


def landmarks_to_feature_vec(hand_landmarks):
    """
    Convierte los landmarks de la mano a un vector numérico.

    MediaPipe Hands da 21 puntos (landmarks).
    Cada punto tiene x, y, z -> 3 números.
    Total: 21 * 3 = 63 números.

    Ese vector (63) es lo que usará el modelo de ML.
    """

    pts = []

    # Extraemos los 21 puntos y los aplanamos a una lista:
    # [x0,y0,z0, x1,y1,z1, ..., x20,y20,z20]
    for lm in hand_landmarks.landmark:
        pts.extend([lm.x, lm.y, lm.z])

    # Convertimos a numpy array (vector) para operar fácil
    pts = np.array(pts, dtype=np.float32)

    # ---------------------------
    # NORMALIZACIÓN (pequeña "fórmula")
    # ---------------------------
    # Restamos la muñeca (landmark 0) para que el modelo no dependa
    # de si tu mano está a la izquierda/derecha/arriba/abajo.
    wrist = pts[0:3]                 # (x,y,z) de la muñeca
    pts = pts - np.tile(wrist, 21)   # repetimos la muñeca 21 veces y restamos

    return pts


# ---------------------------
# 4) ABRIMOS CSV PARA GUARDAR
# ---------------------------
file_exists = os.path.exists(OUT_CSV)

f = open(OUT_CSV, "a", newline="", encoding="utf-8")
writer = csv.writer(f)

# Si es nuevo, escribimos encabezados (columnas)
if not file_exists:
    header = ["label"] + [f"f{i}" for i in range(63)]
    writer.writerow(header)


# ---------------------------
# 5) CONTROL DE GRABACIÓN
# ---------------------------
current_label_idx = 0
collecting = False  # False = no graba, True = graba filas


# ---------------------------
# 6) LOOP PRINCIPAL
# ---------------------------
with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,              # empieza con una mano
    model_complexity=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
) as hands:

    print("✅ Step 2 corriendo.")
    print("Controles: C = grabar on/off | N = siguiente palabra | ESC = salir")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("❌ No se pudo leer frame de la cámara.")
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # MediaPipe procesa el frame y detecta la mano
        result = hands.process(rgb)

        # Etiqueta (palabra) que estamos grabando ahora mismo
        label = LABELS[current_label_idx]
        status = "REC" if collecting else "IDLE"

        # Texto en pantalla
        cv2.putText(frame, f"Label: {label}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Status: {status} | C=rec | N=next | ESC=exit", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Si detecta una mano, sacamos landmarks
        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]

            # Dibujar para que veas que sí detecta
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            # Convertimos landmarks -> features
            feat = landmarks_to_feature_vec(hand)

            # Si collecting está activo, guardamos una fila al CSV
            if collecting:
                writer.writerow([label] + feat.tolist())

        # Mostrar ventana
        cv2.imshow("Step 2 - Collect Data", frame)

        # Leer teclado
        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC
            break
        elif key in (ord('c'), ord('C')):
            collecting = not collecting
        elif key in (ord('n'), ord('N')):
            current_label_idx = (current_label_idx + 1) % len(LABELS)


# ---------------------------
# 7) LIMPIEZA
# ---------------------------
f.close()
cap.release()
cv2.destroyAllWindows()
print("✅ Cerrado. Dataset guardado en:", OUT_CSV)
