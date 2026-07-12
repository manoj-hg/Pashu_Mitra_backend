import torch
import torch.nn as nn
from torchvision.models import swin_v2_t, Swin_V2_T_Weights

class SwinTransformerModel(nn.Module):
    def __init__(self, num_classes=5, freeze_base=True):
        super(SwinTransformerModel, self).__init__()
        self.model = swin_v2_t(weights=Swin_V2_T_Weights.IMAGENET1K_V1)
        
        if freeze_base:
            for param in self.model.parameters():
                param.requires_grad = False
                
        num_ftrs = self.model.head.in_features
        # Replace the head
        self.model.head = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        return self.model(x)
