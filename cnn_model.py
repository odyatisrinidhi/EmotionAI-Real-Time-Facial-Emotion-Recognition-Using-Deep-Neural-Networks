# cnn_model.py
import torch.nn as nn

class SimpleCNN(nn.Module):
    def __init__(self, output_features=128):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 10 * 10, output_features),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
