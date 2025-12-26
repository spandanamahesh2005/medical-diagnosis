from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, Optional
import uvicorn
import os
import sys

# Add current directory to path so imports work
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.src.predictor import DiabetesPredictor

app = FastAPI(
    title="Diabetes Risk Prediction API",
    description="API for predicting diabetes risk using KNN machine learning model",
    version="2.0.0"
)

# Initialize Predictor
try:
    predictor = DiabetesPredictor()
except Exception as e:
    print(f"Error loading model: {e}")
    predictor = None

class PredictionRequest(BaseModel):
    dataset: str # 'pima' or 'social'
    data: Dict[str, Any] # Flexible dict to handle different schemas

@app.get("/")
def read_root():
    return {"status": "online", "message": "Prediction API v2"}

@app.get("/health")
def health_check():
    # Check if ANY model is loaded
    if predictor and predictor.models:
        return {"status": "healthy", "models_loaded": list(predictor.models.keys())}
    return {"status": "unhealthy", "model_loaded": False}

@app.post("/predict")
def predict(req: PredictionRequest):
    if not predictor:
        raise HTTPException(status_code=503, detail="Predictor not initialized")
    
    # Only diabetes dataset is supported now
    if "diabetes" not in predictor.models:
         raise HTTPException(status_code=400, detail="Diabetes model not available/loaded.")
    
    try:
        # Prediction (always use diabetes model)
        result = predictor.predict_patient(req.data, dataset_name="diabetes")
        
        # Advice
        advice = predictor.generate_advice(req.data, result['outcome'], dataset_name="diabetes")
        
        # Neighbors
        neighbors = predictor.get_neighbors(result['processed_features'], dataset_name="diabetes", n=5)
        
        return {
            "prediction": result,
            "advice": advice,
            "neighbors": neighbors
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
