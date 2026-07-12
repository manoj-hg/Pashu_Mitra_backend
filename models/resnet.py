import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

class ResNet50Model(nn.Module):
    def __init__(self, num_classes=5, freeze_base=True):
        super(ResNet50Model, self).__init__()
        self.model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        
        if freeze_base:
            for param in self.model.parameters():
                param.requires_grad = False
                
        num_ftrs = self.model.fc.in_features
        # Replace the classifier
        self.model.fc = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.model(x)
