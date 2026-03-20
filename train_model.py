"""
train_model.py - Train AI Image Detector using MobileNetV2 CNN
Uses CSV-based dataset (ai-vs-human-generated-dataset from Kaggle)

Usage:
    python train_model.py
"""

import os
import csv
import pickle
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# Paths
DATA_ROOT  = os.path.join("data", "raw2")
TRAIN_CSV  = os.path.join(DATA_ROOT, "train.csv")
TEST_CSV   = os.path.join(DATA_ROOT, "test.csv")
MODEL_FILE = os.path.join("data", "model.pkl")

# Settings
MAX_PER_CLASS = 3000
BATCH_SIZE    = 32
EPOCHS        = 10
IMG_SIZE      = 128
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Dataset
class CSVImageDataset(Dataset):
    def __init__(self, csv_path, data_root, max_per_class, transform):
        self.samples   = []
        self.transform = transform

        ai_count   = 0
        real_count = 0

        with open(csv_path, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                label     = int(row['label'])
                file_name = row['file_name']
                img_path  = os.path.join(data_root, file_name)

                if not os.path.exists(img_path):
                    continue

                if label == 1 and ai_count < max_per_class:
                    self.samples.append((img_path, 1))
                    ai_count += 1
                elif label == 0 and real_count < max_per_class:
                    self.samples.append((img_path, 0))
                    real_count += 1

                if ai_count >= max_per_class and real_count >= max_per_class:
                    break

        print(f"   AI samples  : {ai_count}")
        print(f"   Real samples: {real_count}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        return img, label


# Transforms
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# Model
def build_model():
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.last_channel, 2)
    return model.to(DEVICE)


# Train one epoch
def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        correct    += (outputs.argmax(1) == labels).sum().item()
        total      += imgs.size(0)
    return total_loss / total, correct / total


# Evaluate
def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            correct += (model(imgs).argmax(1) == labels).sum().item()
            total   += imgs.size(0)
    return correct / total


# Main
def main():
    print("\n" + "="*55)
    print("   AI Image Detector - CNN Trainer (MobileNetV2)")
    print(f"   Device: {DEVICE}")
    print("="*55)

    print("\nLoading dataset from train.csv...")
    full_dataset = CSVImageDataset(TRAIN_CSV, DATA_ROOT, MAX_PER_CLASS, train_transform)

    # Split into 80% train, 20% test since test.csv has no labels
    total        = len(full_dataset)
    train_size   = int(0.8 * total)
    test_size    = total - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)

    print(f"\nTotal train : {len(train_dataset)}")
    print(f"Total test  : {len(test_dataset)}")

    print("\nBuilding MobileNetV2 model...")
    model     = build_model()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    print(f"\nTraining for {EPOCHS} epochs...\n")
    best_acc   = 0.0
    best_state = model.state_dict()

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion)
        test_acc              = evaluate(model, test_loader)
        scheduler.step()
        print(f"   Epoch {epoch}/{EPOCHS}  |  Loss: {train_loss:.4f}  |  "
              f"Train: {train_acc*100:.1f}%  |  Test: {test_acc*100:.1f}%")
        if test_acc > best_acc:
            best_acc   = test_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    os.makedirs("data", exist_ok=True)
    with open(MODEL_FILE, "wb") as f:
        pickle.dump({
            "type":     "mobilenet_v2",
            "state":    best_state,
            "img_size": IMG_SIZE,
            "accuracy": round(best_acc * 100, 2)
        }, f)

    print(f"\nBest accuracy : {best_acc * 100:.2f}%")
    print(f"Model saved   : {MODEL_FILE}")
    print("\nDone! Restart app.py to use the new model.")
    print("="*55 + "\n")


if __name__ == "__main__":
    main()