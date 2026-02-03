# Sign Language Subtitle Detector (2 Hands)

![Demo](assets/demo.png)

Detector de senas en tiempo real con camara. Usa MediaPipe Hands para extraer 21 landmarks por mano (126 features), entrena un modelo KNN, y genera subtitulos estables con logica de confirmacion y cooldown.

Este repo tiene dos partes:
- Python local para capturar datos, entrenar y probar.
- Web (HTML + JS) que corre en el navegador y se puede desplegar en Vercel.

## Requisitos
- Python 3.10+ en Windows
- Camara web

## Estructura del repo
- `src/`: scripts de captura, entrenamiento y prueba local
- `data/`: CSV generado con tus muestras (no se versiona)
- `models/`: modelo KNN entrenado (no se versiona)
- `tools/`: scripts de soporte (exportar dataset)
- `index.html`, `app.js`, `styles.css`: app web
- `dataset/`: JSON para la web (se versiona)

## Instalacion (Python local)
1. Crear entorno y dependencias:
```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Flujo completo (entrenamiento local)
1. Captura dataset (2 manos):
```bash
python src/step2_collect_data_2hands.py
```
2. Entrena el modelo:
```bash
python src/step3_train_2hands.py
```
3. Prueba en vivo con subtitulos:
```bash
python src/step4_subtitles_2hands.py
```

## Exportar dataset para la web
El navegador no puede usar el modelo de Python, por eso exportamos el dataset para que el KNN corra en JS.

1. Asegurate de tener `data/signs_2hands.csv` (del paso de captura).
2. Exporta el JSON:
```bash
python tools/export_dataset.py
```
Esto crea `dataset/signs_2hands.json`.

## Probar la web en local
No abras `index.html` con doble click. Usa un servidor local.

```bash
python -m http.server 5500
```
Luego abre `http://localhost:5500`.

## Deploy en Vercel
1. Sube al repo estos archivos:
- `index.html`
- `app.js`
- `styles.css`
- `dataset/signs_2hands.json`
2. En Vercel usa Framework "Other".
3. Build Command vacio y Output Directory en la raiz.

Vercel tomara el contenido estatico y la camara funcionara desde el navegador.

## Controles
- U deshacer
- R reset
- Enter imprime frase en consola
- ESC salir (solo en Python)

## Como agregar nuevas palabras
1. Abre `src/step2_collect_data_2hands.py`.
2. Agrega la palabra en la lista `LABELS`.
3. Ejecuta de nuevo la captura para recolectar muestras de esa palabra.
4. Exporta otra vez el JSON:
```bash
python tools/export_dataset.py
```
5. Sube cambios a GitHub y Vercel redeploya.

## Consejos de captura
- Graba varias muestras por palabra, con ligera variacion de angulo y distancia.
- Mantente bien iluminado y con fondo simple.
- Intenta hacer las senas a una velocidad estable.

## Solucion de problemas
- No detecta manos: revisa iluminacion, distancia y permisos de camara.
- Web sin deteccion: confirma que `dataset/signs_2hands.json` exista y se haya subido.
- Confianza baja: aumenta muestras por palabra y vuelve a exportar.
