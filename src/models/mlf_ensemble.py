import torch
import torch.nn as nn

class ModelLevelFusionEnsemble(nn.Module):
    """
    Model-Level Fusion (MLF) Stacking architecture combining features from FLF
    across heterogeneous base classifiers.
    """
    def __init__(self, input_dim=64, num_classes=2, dropout=0.3):
        super(ModelLevelFusionEnsemble, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.classifier(x)
