import torch
import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights

class ViTModel(nn.Module):
    def __init__(self, num_classes=5, freeze_base=True):
        super(ViTModel, self).__init__()
        self.model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        
        if freeze_base:
            for param in self.model.parameters():
                param.requires_grad = False
                
        num_ftrs = self.model.heads.head.in_features
        # Replace the head
        self.model.heads.head = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        return self.model(x)
