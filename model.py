import torch
import torch.nn as nn
from torchvision.models import densenet121, DenseNet121_Weights

class ChestXrayModel(nn.Module):
    def __init__(self, num_classes=14):
        super(ChestXrayModel, self).__init__()
        # Load a pretrained DenseNet121 model
        self.densenet = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
        
        # Replace the classifier layer
        num_ftrs = self.densenet.classifier.in_features
        self.densenet.classifier = nn.Linear(num_ftrs, num_classes)
        
    def forward(self, x):
        # Forward pass returns logits (to be used with BCEWithLogitsLoss)
        return self.densenet(x)

if __name__ == '__main__':
    model = ChestXrayModel()
    dummy_input = torch.randn(1, 3, 224, 224)
    output = model(dummy_input)
    print(f"Output shape: {output.shape} (Expected: [1, 14])")
