import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report

DATA = "data/signs_2hands.csv"
MODEL_OUT = "models/sign_model_2hands.joblib"

os.makedirs("models", exist_ok=True)

df = pd.read_csv(DATA)
if len(df) == 0:
    raise SystemExit("Dataset vacío. Graba datos en Step 2 antes de entrenar.")

X = df.drop(columns=["label"]).values
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=9, weights="distance")
)

model.fit(X_train, y_train)
pred = model.predict(X_test)

print(classification_report(y_test, pred))
joblib.dump(model, MODEL_OUT)
print("Modelo guardado en:", MODEL_OUT)
