from fastapi import APIRouter, UploadFile, File, Depends
from sqlalchemy.orm import Session
import time
import torch
import os
from database.crud import get_db, create_prediction_record
from utils.preprocessing import preprocess_image, get_breed_name

from models.cnn import CustomCNN
from models.resnet import ResNet50Model
from models.efficientnet import EfficientNetB3Model
from models.vit import ViTModel
from models.swin import SwinTransformerModel
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision import transforms
import io
from PIL import Image

router = APIRouter()
models = {}
human_detector = None

def get_human_detector():
    global human_detector
    if human_detector is None:
        human_detector = ssdlite320_mobilenet_v3_large(pretrained=True)
        human_detector.eval()
    return human_detector

def validate_image(image_bytes):
    try:
        detector = get_human_detector()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        transform = transforms.ToTensor()
        tensor = transform(image)
        with torch.no_grad():
            outputs = detector([tensor])
        
        labels = outputs[0]['labels']
        scores = outputs[0]['scores']
        
        cow_detected = False
        other_object_detected = False
        
        # COCO Class 21 is 'cow', 19 is 'horse', 20 is 'sheep' (Buffaloes sometimes register as these)
        valid_classes = [19, 20, 21, 22, 23] 
        
        for i in range(len(labels)):
            label = labels[i].item()
            score = scores[i].item()
            
            # 19: horse, 20: sheep, 21: cow, 22: elephant, 23: bear (bovine-like shapes)
            if label in [19, 20, 21, 22, 23] and score > 0.10:
                cow_detected = True
                
        # STRICT MODE: If we don't explicitly see a cow, reject it immediately.
        if cow_detected:
            return True
        else:
            return False
        
    except Exception as e:
        print(f"Error in validation: {e}")
    return True

def get_model(model_name: str = "cnn"):
    if model_name not in models:
        # Initialize architecture
        if model_name == "cnn":
            model = CustomCNN(num_classes=5)
        elif model_name == "resnet":
            model = ResNet50Model(num_classes=5)
        elif model_name == "efficientnet":
            model = EfficientNetB3Model(num_classes=5)
        elif model_name == "vit":
            model = ViTModel(num_classes=5)
        elif model_name == "swin":
            model = SwinTransformerModel(num_classes=5)
        else:
            return None
            
        # Try loading saved weights
        weights_path = f"saved_models/{model_name}_best.pth"
        
        # Backward compatibility for CNN weights from earlier
        if model_name == "cnn" and not os.path.exists(weights_path) and os.path.exists("saved_models/best_model.pth"):
            weights_path = "saved_models/best_model.pth"
            
        if os.path.exists(weights_path):
            model.load_state_dict(torch.load(weights_path, map_location=torch.device('cpu')))
            print(f"Loaded trained weights for {model_name}.")
        else:
            print(f"No trained weights found for {model_name}. Using random initialization.")
            
        model.eval()
        models[model_name] = model
        
    return models.get(model_name)

@router.post("/predict")
async def predict_breed(
    file: UploadFile = File(...),
    model_name: str = "cnn",
    db: Session = Depends(get_db)
):
    start_time = time.time()
    
    image_bytes = await file.read()
    
    # Universal Object Gatekeeper
    if not validate_image(image_bytes):
        return {
            "error": "NOT A COW. Please upload a picture of cattle or buffalo.",
            "is_cow": False
        }
        
    input_tensor = preprocess_image(image_bytes)
    
    model = get_model(model_name)
    if not model:
        return {"error": f"Model {model_name} not found"}
    
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        confidence, predicted_idx = torch.max(probabilities, dim=0)
        
    inference_time = time.time() - start_time
    
    top_prob, top_catid = torch.topk(probabilities, min(5, len(probabilities)))
    top_predictions = [
        {"breed": get_breed_name(idx.item()), "confidence": float(prob.item()) * 100}
        for idx, prob in zip(top_catid, top_prob)
    ]
    
    breed_name = get_breed_name(predicted_idx.item())
    conf_percent = float(confidence.item()) * 100
    
    create_prediction_record(
        db=db,
        image_path=file.filename,
        breed=breed_name,
        confidence=conf_percent,
        model_used=model_name,
        inference_time=inference_time
    )
    
    return {
        "breed": breed_name,
        "confidence": conf_percent,
        "top_predictions": top_predictions,
        "inference_time": f"{inference_time:.4f} sec",
        "model": model_name
    }
