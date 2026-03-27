import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

import config


class FetalPlaneClassifier(nn.Module):
    """EfficientNet-B0 fine-tuned for fetal plane classification."""

    def __init__(self, num_classes=config.NUM_CLASSES, pretrained=True):
        super().__init__()
        if pretrained:
            self.backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        else:
            self.backbone = efficientnet_b0(weights=None)
        # Replace classifier head
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(config.FEATURE_DIM, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)

    def extract_features(self, x):
        """Extract 1280-dim features from avgpool (penultimate layer)."""
        feat = self.backbone.features(x)
        feat = self.backbone.avgpool(feat)
        feat = torch.flatten(feat, 1)
        return feat

    def get_prediction(self, x):
        """Returns (predicted_class, confidence, softmax_probs)."""
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.softmax(logits, dim=1)
            confidence, predicted = torch.max(probs, dim=1)
            return predicted.item(), confidence.item(), probs

    def freeze_backbone(self):
        for param in self.backbone.features.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        for param in self.backbone.features.parameters():
            param.requires_grad = True


def load_classifier(checkpoint_path=config.CLASSIFIER_PATH,
                    device=config.DEVICE):
    """Load a trained classifier from checkpoint."""
    model = FetalPlaneClassifier(pretrained=False)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device,
                                     weights_only=True))
    model.to(device)
    model.eval()
    return model
