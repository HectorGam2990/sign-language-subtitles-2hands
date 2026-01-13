"""
STEP 3 - ENTRENAR MODELO

Objetivo:
- Leer el CSV (dataset) que hiciste en Step 2
- Separar features (X) y etiquetas/palabras (y)
- Entrenar un clasificador (KNN) que aprenda:
    vector de 63 números -> palabra
- Guardar el modelo entrenado en models/sign_model.joblib

Conceptos:
- Dataset = datos etiquetados (supervised learning)
- Train/Test split = separar para evaluar si generaliza
- StandardScaler = normaliza features para que KNN funcione mejor
- KNN = predice comparando con ejemplos parecidos (vecinos)
"""

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report

DATA = "data/signs.csv"
MODEL_OUT = "models/sign_model.joblib"

# Asegura que exista carpeta models
os.makedirs("models", exist_ok=True)

# ---------------------------
# 1) Leer el CSV (tabla)
# ---------------------------
df = pd.read_csv(DATA)

# X = todas las columnas menos 'label' (63 features)
X = df.drop(columns=["label"]).values

# y = columna label (las palabras)
y = df["label"].values

# ---------------------------
# 2) Separar datos para evaluar
# ---------------------------
# test_size=0.2 -> 20% prueba, 80% entrenamiento
# stratify=y -> mantiene balance de clases
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ---------------------------
# 3) Crear modelo
# ---------------------------
# Pipeline:
#   StandardScaler() normaliza features (muy útil para KNN)
#   KNeighborsClassifier() clasifica por vecinos más cercanos
model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)

# ---------------------------
# 4) Entrenar
# ---------------------------
model.fit(X_train, y_train)

# ---------------------------
# 5) Evaluar
# ---------------------------
pred = model.predict(X_test)
print("\n=== Reporte de clasificación (test) ===")
print(classification_report(y_test, pred))

# ---------------------------
# 6) Guardar modelo entrenado
# ---------------------------
joblib.dump(model, MODEL_OUT)
print("\n✅ Modelo guardado en:", MODEL_OUT)
