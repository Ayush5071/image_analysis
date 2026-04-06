"""
CNN Classifier Module for Medical Image Analysis (PyTorch)
Builds and manages CNN models for Brain MRI and Chest X-ray classification
"""

import os
import numpy as np
import cv2
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image


DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ---------- Model architectures ----------

class ChestXrayModel(nn.Module):
    """
    Chest X-ray classifier using VGG16 transfer learning.
    Classifies Normal vs Pneumonia.
    """
    def __init__(self, num_classes=2):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        # Freeze early layers
        for param in list(vgg.features.parameters())[:-8]:
            param.requires_grad = False
        self.features = vgg.features
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = self.classifier(x)
        return x


class BrainMRIModel(nn.Module):
    """
    Brain MRI abnormality detection CNN.
    Classifies Normal vs Abnormal (tumor/lesion).
    """
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def build_chest_xray_model(num_classes=2):
    model = ChestXrayModel(num_classes).to(DEVICE)
    return model


def build_brain_mri_model(num_classes=2):
    model = BrainMRIModel(num_classes).to(DEVICE)
    return model


# ---------- Transforms ----------

def get_chest_transform(train=False):
    if train:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.RandomAffine(0, translate=(0.1, 0.1)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def get_brain_transform(train=False):
    if train:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(20),
            transforms.RandomAffine(0, translate=(0.15, 0.15)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


# ---------- Prediction ----------

def preprocess_for_prediction(img_path, transform):
    """Load and preprocess an image for model prediction."""
    img = Image.open(img_path).convert('RGB')
    return transform(img).unsqueeze(0).to(DEVICE)


def predict_chest_xray(model, img_path):
    """Predict chest x-ray as Normal or Pneumonia."""
    model.eval()
    transform = get_chest_transform(train=False)
    img = preprocess_for_prediction(img_path, transform)

    with torch.no_grad():
        outputs = model(img)
        probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()

    class_idx = int(np.argmax(probs))
    labels = ['NORMAL', 'PNEUMONIA']
    return {
        'class': labels[class_idx],
        'confidence': float(probs[class_idx]),
        'probabilities': {
            'NORMAL': float(probs[0]),
            'PNEUMONIA': float(probs[1]),
        }
    }


def predict_brain_mri(model, img_path):
    """Predict brain MRI as Normal or Abnormal."""
    model.eval()
    transform = get_brain_transform(train=False)
    img = preprocess_for_prediction(img_path, transform)

    with torch.no_grad():
        outputs = model(img)
        probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()

    class_idx = int(np.argmax(probs))
    labels = ['NORMAL', 'ABNORMAL (Tumor/Lesion Detected)']
    return {
        'class': labels[class_idx],
        'confidence': float(probs[class_idx]),
        'probabilities': {
            'NORMAL': float(probs[0]),
            'ABNORMAL': float(probs[1]),
        }
    }


def load_trained_model(model_path, model_type='chest'):
    """Load a trained model from disk."""
    if not os.path.exists(model_path):
        return None
    if model_type == 'chest':
        model = ChestXrayModel(num_classes=2).to(DEVICE)
    else:
        model = BrainMRIModel(num_classes=2).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.eval()
    return model
