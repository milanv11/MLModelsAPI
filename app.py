from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# Load your model
model = joblib.load("model/model.pkl")

app = FastAPI()

class Features(BaseModel):
    T3: float
    T8: float
    RH_out: float
    lights: float
    Press_mm_hg: float
    timestamp: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(features: Features):
    df = pd.DataFrame([features.dict()])
    prediction = model.predict(df)
    return {"prediction": prediction.tolist()}