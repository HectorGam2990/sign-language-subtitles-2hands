import csv
import json
import math
from pathlib import Path

DATA_CSV = Path("data/signs_2hands.csv")
OUT_JSON = Path("dataset/signs_2hands.json")
K_NEIGHBORS = 9


def load_csv(path: Path):
    labels = []
    features = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            return labels, features
        for row in reader:
            if not row:
                continue
            label = row[0]
            values = [float(v) for v in row[1:]]
            labels.append(label)
            features.append(values)
    return labels, features


def compute_mean_std(features):
    count = len(features)
    dim = len(features[0])
    mean = [0.0] * dim
    for row in features:
        for i, value in enumerate(row):
            mean[i] += value
    mean = [v / count for v in mean]
    variance = [0.0] * dim
    for row in features:
        for i, value in enumerate(row):
            diff = value - mean[i]
            variance[i] += diff * diff
    std = []
    for v in variance:
        value = math.sqrt(v / count)
        std.append(value if value > 1e-12 else 1.0)
    return mean, std


def main():
    if not DATA_CSV.exists():
        raise SystemExit("No se encontro data/signs_2hands.csv")
    labels, features = load_csv(DATA_CSV)
    if not features:
        raise SystemExit("Dataset vacio. Graba datos en Step 2 antes de exportar.")
    mean, std = compute_mean_std(features)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "labels": labels,
        "features": features,
        "mean": mean,
        "std": std,
        "k": K_NEIGHBORS,
        "version": 1,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=True), encoding="utf-8")
    print("Exportado:", OUT_JSON)


if __name__ == "__main__":
    main()
