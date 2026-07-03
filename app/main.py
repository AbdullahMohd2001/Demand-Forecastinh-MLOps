import os
import uvicorn
import pandas as pd
import mlflow.sklearn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Production Retail Demand Forecasting Service")

# Point to your local MLflow tracking server model registry
mlflow.set_tracking_uri("sqlite:///mlflow.db")
MODEL_URI = "models:/RandomForestDemandModel/1"

class IngestionPayload(BaseModel):
    day_of_week: int
    promo_active: int
    historical_velocity: float
    inventory_level: int

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/predict")
def predict_demand(payload: IngestionPayload):
    try:
        # Load the trained model dynamically from MLflow
        model = mlflow.sklearn.load_model(MODEL_URI)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Model artifact not ready or MLflow server offline: {str(e)}")
    
    # Convert incoming JSON payload to a DataFrame matching training features
    input_data = pd.DataFrame([payload.model_dump()])
    
    try:
        prediction = model.predict(input_data)[0]
        return {
            "predicted_demand": round(float(prediction), 2),
            "unit": "items"
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Inference Failure: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)