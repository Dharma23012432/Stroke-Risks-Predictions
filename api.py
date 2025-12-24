from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and columns
model = joblib.load("stroke_model.pkl")
model_columns = joblib.load("model_columns.pkl")

class StrokeInput(BaseModel):
    gender: str
    age: float
    hypertension: int
    heart_disease: int
    ever_married: str
    work_type: str
    Residence_type: str
    avg_glucose_level: float
    bmi: float
    smoking_status: str

@app.post("/predict")
def predict(data: StrokeInput):
    # Convert to dict
    input_dict = data.dict()

    # One-hot encode like training
    row = {col: 0 for col in model_columns}
    for key, value in input_dict.items():
        if f"{key}_{value}" in row:   # handle categorical
            row[f"{key}_{value}"] = 1
        elif key in row:              # handle numeric
            row[key] = value

    # Convert to array
    user_input = np.array([list(row.values())])

    prob = model.predict_proba(user_input)[0][1]

    # Risk levels
    if prob < 0.10:
        risk_level = "LOW"
        color = "green"
    elif prob < 0.20:
        risk_level = "MEDIUM"
        color = "orange"
    else:
        risk_level = "HIGH"
        color = "red"

    return {
        "risk_level": risk_level,
        "probability": float(prob * 100),
        "color": color
    }


# Serve the existing index.html at the root so GET / doesn't return 404
@app.get("/")
def read_root():
    index_path = "index.html"
    if os.path.exists(index_path):
        return FileResponse(index_path, media_type="text/html")
    return Response(status_code=404)


# Handle favicon requests (return 204 No Content if not present)
@app.get("/favicon.ico")
def favicon():
    fav_path = "favicon.ico"
    if os.path.exists(fav_path):
        return FileResponse(fav_path)
    return Response(status_code=204)
