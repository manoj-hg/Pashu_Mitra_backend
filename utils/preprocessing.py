from torchvision import transforms
from PIL import Image
import io

def preprocess_image(image_bytes: bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                             std=[0.229, 0.224, 0.225])
    ])
    
    return transform(image).unsqueeze(0) # Add batch dimension

def get_breed_name(class_idx: int):
    # Mapping based on dataset folders
    breeds = [
        "Ayrshire cattle",
        "Brown Swiss cattle",
        "Holstein Friesian cattle",
        "Jersey cattle",
        "Red Dane cattle"
    ]
    if 0 <= class_idx < len(breeds):
        return breeds[class_idx]
    return "Unknown"
