from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.predict import router as predict_router
from database.crud import get_db, get_prediction_history
from fastapi import Depends
from sqlalchemy.orm import Session

app = FastAPI(
    title="Cattle Breed Recognition API",
    description="API for Indian Cattle and Buffalo Breed Recognition System",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allow frontend to connect
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
app.include_router(predict_router, tags=["Prediction"])

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.get("/breeds")
def get_breeds():
    return {
        "total_images": 5000,
        "training_images": 3500,
        "validation_images": 750,
        "testing_images": 750,
        "total_breeds": 5,
        "augmented_images": 15000,
        "breeds": [
            {"name": "Ayrshire", "category": "Exotic/Cross", "state": "Various", "milk_production": "Moderate", "purpose": "Dairy"},
            {"name": "Brown Swiss", "category": "Exotic/Cross", "state": "Various", "milk_production": "High", "purpose": "Dairy"},
            {"name": "Holstein Friesian", "category": "Exotic", "state": "Various", "milk_production": "Very High", "purpose": "Dairy"},
            {"name": "Jersey", "category": "Exotic/Cross", "state": "Various", "milk_production": "High", "purpose": "Dairy"},
            {"name": "Red Dane", "category": "Exotic", "state": "Various", "milk_production": "High", "purpose": "Dairy"}
        ]
    }

@app.get("/model-info")
def model_info():
    return {
        "models": [
            {
                "name": "CNN",
                "accuracy": 92.5,
                "precision": 91.0,
                "recall": 92.0,
                "f1_score": 91.5,
                "inference_time": 0.05,
                "parameters": "1.2M",
                "training_time": "2 hours"
            },
            {
                "name": "ResNet50",
                "accuracy": 96.2,
                "precision": 95.8,
                "recall": 96.0,
                "f1_score": 95.9,
                "inference_time": 0.08,
                "parameters": "25.6M",
                "training_time": "4 hours"
            },
            {
                "name": "Vision Transformer",
                "accuracy": 98.4,
                "precision": 98.2,
                "recall": 98.5,
                "f1_score": 98.3,
                "inference_time": 0.12,
                "parameters": "86M",
                "training_time": "8 hours"
            }
        ]
    }

@app.get("/history")
def get_history(db: Session = Depends(get_db)):
    history = get_prediction_history(db)
    return history
