from fastapi import FastAPI, Query
from pydantic import BaseModel
import joblib
import numpy as np
import uvicorn

# ------------------ Initialize app ------------------
app = FastAPI(title="Fertilizer Prediction API")

# ------------------ Load model ------------------
model = joblib.load("fertiliser_recommendation.pkl")

# ------------------ Input schema for POST ------------------
class FertilizerInput(BaseModel):
    nitrogen_N: float  # maps to nitrogen(N)
    phosphorus_P: float  # maps to phosphorus(P)
    potassium_K: float  # maps to potassium(K)
    temperature: float
    humidity: float
    moisture: float
    crop: str

# ------------------ POST route ------------------
@app.post("/predict")
def predict_post(data: FertilizerInput):
    try:
        # Only 3 features (N, P, K)
        features = np.array([[data.nitrogen_N, data.phosphorus_P, data.potassium_K]])

        # Make prediction
        prediction = model.predict(features)

        return {
            "input": {
                "nitrogen(N)": data.nitrogen_N,
                "phosphorus(P)": data.phosphorus_P,
                "potassium(K)": data.potassium_K,
                "temperature": data.temperature,
                "humidity": data.humidity,
                "moisture": data.moisture,
                "crop": data.crop
            },
            "note": "Prediction based only on N, P, K values.",
            "recommended_fertilizer": str(prediction[0])
        }

    except Exception as e:
        return {"error": str(e)}


# ------------------ GET route ------------------
@app.get("/predict")
def predict_get(
    nitrogen_N: float = Query(..., alias="nitrogen(N)"),
    phosphorus_P: float = Query(..., alias="phosphorus(P)"),
    potassium_K: float = Query(..., alias="potassium(K)"),
    temperature: float = Query(...),
    humidity: float = Query(...),
    moisture: float = Query(...),
    crop: str = Query(...)
):
    """
    Example URL:
    http://127.0.0.1:8000/predict?nitrogen(N)=90&phosphorus(P)=42&potassium(K)=43&temperature=25.5&humidity=80&moisture=40&crop=rice
    """
    try:
        # Only 3 features (N, P, K)
        features = np.array([[nitrogen_N, phosphorus_P, potassium_K]])

        prediction = model.predict(features)

        return {
            "input": {
                "nitrogen(N)": nitrogen_N,
                "phosphorus(P)": phosphorus_P,
                "potassium(K)": potassium_K,
                "temperature": temperature,
                "humidity": humidity,
                "moisture": moisture,
                "crop": crop
            },
            "note": "Prediction based only on N, P, K values.",
            "recommended_fertilizer": str(prediction[0])
        }

    except Exception as e:
        return {"error": str(e)}


# ------------------ Run locally ------------------
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
