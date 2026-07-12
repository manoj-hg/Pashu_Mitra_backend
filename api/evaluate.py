import os
import sys
import argparse
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from models.cnn import CustomCNN
from models.resnet import ResNet50Model
from models.efficientnet import EfficientNetB3Model
from models.vit import ViTModel
from models.swin import SwinTransformerModel

LOCAL_PATH = r"C:\Users\Manoj H G\Downloads\archive\Cattle Breeds"
DATASET_PATH = LOCAL_PATH if os.path.exists(LOCAL_PATH) else "./dataset"

def get_model(model_name, num_classes):
    if model_name == 'cnn':
        return CustomCNN(num_classes=num_classes)
    elif model_name == 'resnet':
        return ResNet50Model(num_classes=num_classes)
    elif model_name == 'efficientnet':
        return EfficientNetB3Model(num_classes=num_classes)
    elif model_name == 'vit':
        return ViTModel(num_classes=num_classes)
    elif model_name == 'swin':
        return SwinTransformerModel(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")

def evaluate_model(model_name):
    print(f"Evaluating Model {model_name.upper()}...")
    MODEL_PATH = f"saved_models/{model_name}_best.pth"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    if not os.path.exists(DATASET_PATH):
        print("Dataset not found!")
        return
        
    dataset = datasets.ImageFolder(root=DATASET_PATH, transform=transform)
    test_loader = DataLoader(dataset, batch_size=32, shuffle=False)
    
    model = get_model(model_name, len(dataset.classes)).to(device)
    
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print(f"Loaded saved weights for {model_name}.")
    else:
        print(f"No saved weights found for {model_name}! Evaluating with random initialization.")
        
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    print("\n--- Classification Report ---")
    print(classification_report(all_labels, all_preds, target_names=dataset.classes))
    
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=dataset.classes, yticklabels=dataset.classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix - {model_name.upper()}')
    
    os.makedirs('saved_models', exist_ok=True)
    plt.savefig(f'saved_models/confusion_matrix_{model_name}.png')
    print(f"Saved confusion matrix plot to saved_models/confusion_matrix_{model_name}.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='resnet', choices=['cnn', 'resnet', 'efficientnet', 'vit', 'swin'],
                        help="Model to evaluate")
    args = parser.parse_args()
    
    evaluate_model(args.model)
