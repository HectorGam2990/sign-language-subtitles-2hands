# Sign Language Subtitle Detector (2 Hands) - Computer Vision + ML

Proyecto que detecta señas con la cámara (2 manos) usando MediaPipe, entrena un modelo (KNN) y genera subtítulos en tiempo real.

## Features
- Detección de manos (MediaPipe Hands)
- Extracción de features: 21 landmarks por mano -> 126 features (2 manos)
- Normalización por muñeca
- Modelo KNN con pipeline (StandardScaler + KNN)
- Subtítulos con lógica de "commit" (estabilidad + cooldown)
- Clase REST para reducir predicciones falsas
- Controles: ESC salir | U deshacer | R reset | Enter imprimir frase

## Setup
```bash
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
pip install -r requirements.txt
