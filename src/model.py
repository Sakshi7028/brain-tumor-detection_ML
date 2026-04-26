import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import timm


class EfficientNetModel(nn.Module):
    """EfficientNet-B3 for high accuracy"""
    
    def __init__(self, num_classes=4, pretrained=True):
        super(EfficientNetModel, self).__init__()
        
        # Load pretrained EfficientNet
        self.backbone = timm.create_model('efficientnet_b3', pretrained=pretrained)
        
        # Get the number of features from the last layer
        num_features = self.backbone.classifier.in_features
        
        # Replace classifier
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)
    
    def get_features(self, x):
        """Extract features for visualization"""
        return self.backbone.forward_features(x)

class ResNet152Model(nn.Module):
    """ResNet152 for high accuracy"""
    
    def __init__(self, num_classes=4, pretrained=True):
        super(ResNet152Model, self).__init__()
        
        self.backbone = models.resnet152(pretrained=pretrained)
        num_features = self.backbone.fc.in_features
        
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

class DenseNetModel(nn.Module):
    """DenseNet201 for high accuracy"""
    
    def __init__(self, num_classes=4, pretrained=True):
        super(DenseNetModel, self).__init__()
        
        self.backbone = models.densenet201(pretrained=pretrained)
        num_features = self.backbone.classifier.in_features
        
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

class EnsembleModel(nn.Module):
    """Ensemble of multiple models for maximum accuracy"""
    
    def __init__(self, num_classes=4, device='cuda'):
        super(EnsembleModel, self).__init__()
        
        self.device = device
        self.models = nn.ModuleList([
            EfficientNetModel(num_classes).to(device),
            ResNet152Model(num_classes).to(device),
            DenseNetModel(num_classes).to(device)
        ])
        
    def forward(self, x):
        outputs = []
        for model in self.models:
            outputs.append(model(x))
        
        # Average the predictions
        return torch.stack(outputs).mean(0)
    
    def get_individual_predictions(self, x):
        """Get predictions from each model in ensemble"""
        predictions = []
        for model in self.models:
            with torch.no_grad():
                pred = F.softmax(model(x), dim=1)
                predictions.append(pred)
        return torch.stack(predictions)

def get_model(model_name='efficientnet', num_classes=4, pretrained=True):
    """
    Factory function to get the specified model
    """
    
    if model_name.lower() == 'efficientnet':
        model = EfficientNetModel(num_classes=num_classes, pretrained=pretrained)
        print(f"Created EfficientNet-B3 model with {num_classes} classes")
    elif model_name.lower() == 'resnet152':
        model = ResNet152Model(num_classes=num_classes, pretrained=pretrained)
        print(f"Created ResNet152 model with {num_classes} classes")
    elif model_name.lower() == 'densenet':
        model = DenseNetModel(num_classes=num_classes, pretrained=pretrained)
        print(f"Created DenseNet201 model with {num_classes} classes")
    elif model_name.lower() == 'ensemble':
        model = EnsembleModel(num_classes=num_classes)
        print(f"Created Ensemble model with {num_classes} classes")
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    return model

def count_parameters(model):
    """Count total and trainable parameters"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n{'='*50}")
    print(f"MODEL PARAMETERS")
    print(f"{'='*50}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"{'='*50}\n")
    
    return total_params, trainable_params