# Stroke Prediction

Small demo that trains a calibrated RandomForest to predict stroke risk and exposes a simple FastAPI endpoint.

Contents
- `train_model.py` — trains the model and writes `stroke_model.pkl` and `model_columns.pkl`.
- `api.py` — FastAPI app exposing `POST /predict` and serves `index.html`.
- `index.html` — simple single-page UI to call the API.
- `styles.css` — UI styles.
- `stroke-data.csv` — the training data (not included in remote unless you choose to push it).

Quick start (Windows PowerShell)

```powershell
# create and activate a venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r .\requirements.txt

# train (creates model files)
python .\train_model.py

# run the API
python -m uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

Notes
- If you plan to publish this repo on GitHub, consider excluding large or sensitive files (for example, raw data or secrets). See `.gitignore`.
