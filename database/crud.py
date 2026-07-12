from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from .models import Base, PredictionHistory

SQLALCHEMY_DATABASE_URL = "sqlite:///./cattle_breeds.db"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def create_prediction_record(db, image_path, breed, confidence, model_used, inference_time, user_id=None):
    db_record = PredictionHistory(
        image_path=image_path,
        breed=breed,
        confidence=confidence,
        model_used=model_used,
        inference_time=inference_time,
        user_id=user_id
    )
    db.add(db_record)
    db.commit()
    db.refresh(db_record)
    return db_record

def get_prediction_history(db, limit: int = 100):
    return db.query(PredictionHistory).order_by(PredictionHistory.timestamp.desc()).limit(limit).all()
