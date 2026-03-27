import os
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

import config
from dataset import get_dataloaders
from classifier import FetalPlaneClassifier


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="Train", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_classifier(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="Eval", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return correct / total, total_loss / total


def train_classifier():
    device = config.DEVICE
    print(f"Training on {device}")

    train_loader, test_loader = get_dataloaders()
    print(f"Train: {len(train_loader.dataset)} | Test: {len(test_loader.dataset)}")

    model = FetalPlaneClassifier(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()

    # Phase 1: Freeze backbone
    model.freeze_backbone()
    optimizer = torch.optim.Adam(model.backbone.classifier.parameters(),
                                 lr=config.CLASSIFIER_LR)
    scheduler = ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    best_acc = 0.0
    os.makedirs(os.path.dirname(config.CLASSIFIER_PATH), exist_ok=True)

    for epoch in range(config.CLASSIFIER_EPOCHS):
        # Switch to full fine-tuning after freeze epochs
        if epoch == config.CLASSIFIER_FREEZE_EPOCHS:
            print("Unfreezing backbone...")
            model.unfreeze_backbone()
            optimizer = torch.optim.Adam([
                {"params": model.backbone.features.parameters(),
                 "lr": config.CLASSIFIER_LR / 10},
                {"params": model.backbone.classifier.parameters(),
                 "lr": config.CLASSIFIER_LR},
            ])
            scheduler = ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device)
        val_acc, val_loss = evaluate_classifier(
            model, test_loader, criterion, device)
        scheduler.step(val_loss)

        lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch+1:2d}/{config.CLASSIFIER_EPOCHS} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | LR: {lr:.6f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), config.CLASSIFIER_PATH)
            print(f"  -> Saved best model (acc={best_acc:.4f})")

    print(f"\nBest validation accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    train_classifier()
