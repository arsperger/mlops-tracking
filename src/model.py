"""Фабрика модели ResNet18 для бинарной классификации."""
import torch
import torch.nn as nn
from torchvision import models


def build_resnet18(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_checkpoint(path: str, device: str = 'cpu') -> nn.Module:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_resnet18(num_classes=ckpt.get('num_classes', 2), pretrained=False)
    model.load_state_dict(ckpt['model_state_dict'])
    return model.to(device)


def save_checkpoint(model: nn.Module, path: str, **extra) -> None:
    payload = {'model_state_dict': model.state_dict(),
               'arch': 'resnet18', 'num_classes': 2}
    payload.update(extra)
    torch.save(payload, path)
