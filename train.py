"""
Training Script for Medical Image Analysis Models (PyTorch)
Trains CNN models for both Brain MRI and Chest X-ray classification
"""

import os
import sys
import json
import random
import numpy as np
import cv2
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split, Subset
from torchvision.datasets import ImageFolder
from sklearn.metrics import classification_report, confusion_matrix
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.classifier import (
    build_chest_xray_model, build_brain_mri_model,
    get_chest_transform, get_brain_transform, DEVICE
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models', 'pretrained')
os.makedirs(MODELS_DIR, exist_ok=True)


# ---------- Custom dataset for Brain MRI ----------

class BrainMRIDataset(Dataset):
    """
    Loads Brain MRI images and determines labels from mask files.
    Label 0 = normal (mask all zeros), Label 1 = abnormal (mask has non-zero pixels).
    """
    def __init__(self, dataset_dir, transform=None):
        self.transform = transform
        self.samples = []  # (img_path, label)

        patient_dirs = [
            d for d in os.listdir(dataset_dir)
            if os.path.isdir(os.path.join(dataset_dir, d)) and d.startswith('TCGA')
        ]

        for patient in patient_dirs:
            patient_path = os.path.join(dataset_dir, patient)
            files = os.listdir(patient_path)
            img_files = [f for f in files if f.endswith('.tif') and '_mask' not in f]

            for img_file in img_files:
                img_path = os.path.join(patient_path, img_file)
                mask_file = img_file.replace('.tif', '_mask.tif')
                mask_path = os.path.join(patient_path, mask_file)

                if os.path.exists(mask_path):
                    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                    if mask is not None:
                        label = 1 if np.any(mask > 0) else 0
                        self.samples.append((img_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label


def train_model(model, train_loader, val_loader, epochs, model_path, lr=1e-4):
    """Generic training loop."""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)

    best_val_acc = 0.0
    history = {'train_acc': [], 'val_acc': [], 'train_loss': [], 'val_loss': []}

    for epoch in range(epochs):
        # Train
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        train_loss /= train_total
        train_acc = train_correct / train_total

        # Validate
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= val_total
        val_acc = val_correct / val_total

        scheduler.step(val_loss)

        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        print(f"  Epoch {epoch + 1}/{epochs} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_path)
            print(f"  ✅ Saved best model (val_acc={val_acc:.4f})")

    return history, best_val_acc


def evaluate_model(model, test_loader, class_names):
    """Evaluate model on test set and print metrics."""
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    test_acc = np.mean(np.array(all_preds) == np.array(all_labels))
    print(f"\n  Test Accuracy: {test_acc:.4f}")
    print("\n  Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    print("  Confusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))
    return test_acc


def train_chest_xray_model():
    """Train the Chest X-ray classification model."""
    print("\n" + "=" * 60)
    print("  TRAINING CHEST X-RAY MODEL (Normal vs Pneumonia)")
    print("=" * 60)

    dataset_dir = os.path.join(BASE_DIR, 'chest_xray_dataset', 'chest_xray')
    train_dir = os.path.join(dataset_dir, 'train')
    val_dir = os.path.join(dataset_dir, 'val')
    test_dir = os.path.join(dataset_dir, 'test')

    if not os.path.exists(train_dir):
        dataset_dir = os.path.join(BASE_DIR, 'chest_xray_dataset')
        train_dir = os.path.join(dataset_dir, 'train')
        val_dir = os.path.join(dataset_dir, 'val')
        test_dir = os.path.join(dataset_dir, 'test')

    for d in [train_dir, val_dir, test_dir]:
        if not os.path.exists(d):
            print(f"  [ERROR] Directory not found: {d}")
            return None

    # CPU-friendly settings — reduce if still too slow
    BATCH_SIZE = 8
    EPOCHS = 5
    MAX_TRAIN_SAMPLES = 500   # increase if you have more time/RAM
    MAX_VAL_SAMPLES = 100
    MAX_TEST_SAMPLES = 100

    train_dataset = ImageFolder(train_dir, transform=get_chest_transform(train=True))
    val_dataset   = ImageFolder(val_dir,   transform=get_chest_transform(train=False))
    test_dataset  = ImageFolder(test_dir,  transform=get_chest_transform(train=False))

    # Subset to keep training manageable on CPU
    def make_subset(ds, n):
        idx = list(range(len(ds)))
        random.shuffle(idx)
        return Subset(ds, idx[:min(n, len(ds))])

    train_dataset = make_subset(train_dataset, MAX_TRAIN_SAMPLES)
    val_dataset   = make_subset(val_dataset,   MAX_VAL_SAMPLES)
    test_dataset  = make_subset(test_dataset,  MAX_TEST_SAMPLES)

    print(f"  Classes: {ImageFolder(train_dir).classes}")
    print(f"  Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)} (limited for CPU)")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = build_chest_xray_model()
    model_path = os.path.join(MODELS_DIR, 'chest_xray_model.pth')

    print(f"\n  Training on: {DEVICE}")
    print(f"  Model params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable\n")

    history, best_acc = train_model(model, train_loader, val_loader, EPOCHS, model_path)

    # Load best and evaluate
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    test_acc = evaluate_model(model, test_loader, train_dataset.dataset.classes)

    # Save history
    history_path = os.path.join(MODELS_DIR, 'chest_xray_history.json')
    history['test_accuracy'] = float(test_acc)
    history['timestamp'] = datetime.now().isoformat()
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\n  ✅ Model saved to: {model_path}")
    return model


def train_brain_mri_model():
    """Train the Brain MRI abnormality detection model."""
    print("\n" + "=" * 60)
    print("  TRAINING BRAIN MRI ABNORMALITY DETECTION MODEL")
    print("=" * 60)

    dataset_dir = os.path.join(BASE_DIR, 'brain_mri_dataset', 'kaggle_3m')
    if not os.path.exists(dataset_dir):
        dataset_dir = os.path.join(BASE_DIR, 'brain_mri_dataset')

    # Create datasets
    full_dataset = BrainMRIDataset(dataset_dir, transform=get_brain_transform(train=True))
    print(f"  Total samples: {len(full_dataset)}")

    labels = [s[1] for s in full_dataset.samples]
    print(f"  Normal: {labels.count(0)}, Abnormal: {labels.count(1)}")

    if len(full_dataset) < 10:
        print("  [ERROR] Not enough images.")
        return None

    # Split: 70/20/10
    total = len(full_dataset)
    train_size = int(0.7 * total)
    val_size = int(0.2 * total)
    test_size = total - train_size - val_size

    train_set, val_set, test_set = random_split(
        full_dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Override transforms for val/test (no augmentation)
    val_transform = get_brain_transform(train=False)

    class SubsetWithTransform(Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform
        def __len__(self):
            return len(self.subset)
        def __getitem__(self, idx):
            img_path, label = self.subset.dataset.samples[self.subset.indices[idx]]
            img = Image.open(img_path).convert('RGB')
            if self.transform:
                img = self.transform(img)
            return img, label

    val_set_t = SubsetWithTransform(val_set, val_transform)
    test_set_t = SubsetWithTransform(test_set, val_transform)

    # CPU-friendly settings
    BATCH_SIZE = 8
    EPOCHS = 5
    MAX_SAMPLES = 200   # increase if you have more time/RAM

    # Re-limit after split if total is large
    def limit_subset(ds, n):
        idx = list(range(len(ds)))
        random.shuffle(idx)
        return Subset(ds, idx[:min(n, len(ds))])

    train_set = limit_subset(train_set, int(MAX_SAMPLES * 0.7))
    val_set_t = limit_subset(val_set_t, int(MAX_SAMPLES * 0.2))
    test_set_t = limit_subset(test_set_t, int(MAX_SAMPLES * 0.1))

    print(f"  Train: {len(train_set)}, Val: {len(val_set_t)}, Test: {len(test_set_t)} (limited for CPU)")

    train_loader = DataLoader(train_set,   batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_set_t,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_set_t,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = build_brain_mri_model()
    model_path = os.path.join(MODELS_DIR, 'brain_mri_model.pth')

    print(f"\n  Training on: {DEVICE}")
    print(f"  Model params: {sum(p.numel() for p in model.parameters()):,} trainable\n")

    history, best_acc = train_model(model, train_loader, val_loader, EPOCHS, model_path)

    # Load best and evaluate
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    test_acc = evaluate_model(model, test_loader, ['NORMAL', 'ABNORMAL'])

    # Save history
    history_path = os.path.join(MODELS_DIR, 'brain_mri_history.json')
    history['test_accuracy'] = float(test_acc)
    history['timestamp'] = datetime.now().isoformat()
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\n  ✅ Model saved to: {model_path}")
    return model


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train Medical Image Analysis Models')
    parser.add_argument('--model', type=str, choices=['chest', 'brain', 'all'], default='all',
                        help='Which model to train: chest, brain, or all')
    args = parser.parse_args()

    if args.model in ('chest', 'all'):
        train_chest_xray_model()

    if args.model in ('brain', 'all'):
        train_brain_mri_model()

    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE!")
    print("=" * 60)
