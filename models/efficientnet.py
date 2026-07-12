import torch
import torch.nn as nn
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights

class EfficientNetB3Model(nn.Module):
    def __init__(self, num_classes=5, freeze_base=True):
        super(EfficientNetB3Model, self).__init__()
        self.model = efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1)
        
        if freeze_base:
            for param in self.model.parameters():
                param.requires_grad = False
                
        num_ftrs = self.model.classifier[1].in_features
        # Replace the classifier
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_ftrs, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.model(x)
