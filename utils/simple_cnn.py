import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """
    A lightweight CNN for 32x32 RGB images (e.g., CIFAR-10 style).
    
    Architecture:
      Conv(3->12, 5) -> ReLU -> MaxPool(2)  -> [12, 14, 14]
      Conv(12->24, 5) -> ReLU -> MaxPool(2) -> [24, 5, 5]
      Flatten -> FC(600->120) -> ReLU
      FC(120->84) -> ReLU
      FC(84->num_classes)
    """
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 12, 5)   # (12, 28, 28)
        self.pool  = nn.MaxPool2d(2, 2)   # (12, 14, 14)
        self.conv2 = nn.Conv2d(12, 24, 5)  # (24, 10, 10) -> pool -> (24, 5, 5)
        self.fc1   = nn.Linear(24 * 5 * 5, 120)
        self.fc2   = nn.Linear(120, 84)
        self.fc3   = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class SimpleCNNWithFeatures(nn.Module):
    """
    Extended SimpleCNN that returns intermediate features for hybrid architectures.
    
    This version extracts spatial feature maps from the last convolutional layer
    before flattening, which can be fed to a transformer for global context modeling.
    
    For hybrid use: set return_features=True to get spatial features.
    For standalone use: set return_features=False for classification output.
    """
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 12, 5)   # (12, 28, 28)
        self.pool  = nn.MaxPool2d(2, 2)   # (12, 14, 14)
        self.conv2 = nn.Conv2d(12, 24, 5)  # (24, 10, 10) -> pool -> (24, 5, 5)
        self.fc1   = nn.Linear(24 * 5 * 5, 120)
        self.fc2   = nn.Linear(120, 84)
        self.fc3   = nn.Linear(84, num_classes)

    def forward(self, x, return_features: bool = False):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        
        if return_features:
            # Return spatial features: [B, 24, 5, 5]
            return x
        
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)
