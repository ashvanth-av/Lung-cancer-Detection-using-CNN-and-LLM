"""
Training Script – Lung Cancer Detection (EfficientNet / CNN / ViT)
Usage:
    python train.py --model efficientnet --epochs 50 --data_dir ./data/processed
"""

import os
import argparse
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
import cv2
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from models.efficientnet_model import get_model
from config import config


# ── Dataset ────────────────────────────────────────────────────────────────────
class LIDCDataset(Dataset):
    """
    Expects data_dir with structure:
        data_dir/
            benign/   *.png
            malignant/ *.png
    """

    def __init__(self, data_dir: str, split: str = "train", image_size: int = 224):
        self.image_size = image_size
        self.samples = []   # (path, label)
        self.split = split

        for label_idx, class_name in enumerate(["benign", "malignant"]):
            class_dir = os.path.join(data_dir, split, class_name)
            if not os.path.isdir(class_dir):
                print(f"[Dataset] WARNING: {class_dir} not found, skipping.")
                continue
            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".png", ".jpg", ".jpeg", ".npy")):
                    self.samples.append((os.path.join(class_dir, fname), label_idx))

        self.class_counts = [
            sum(1 for _, l in self.samples if l == 0),
            sum(1 for _, l in self.samples if l == 1),
        ]
        print(f"[Dataset] {split}: {len(self.samples)} samples | "
              f"Benign: {self.class_counts[0]} | Malignant: {self.class_counts[1]}")

        # Augmentation
        if split == "train":
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        if path.endswith(".npy"):
            img = np.load(path)
            if img.ndim == 2:
                img = np.stack([img] * 3, axis=-1)
            img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
            img = Image.fromarray(img)
        else:
            img = Image.open(path).convert("RGB")
        return self.transform(img), label

    def get_sampler(self):
        """Weighted sampler to handle class imbalance."""
        total = len(self.samples)
        weights = [total / (2 * self.class_counts[l]) for _, l in self.samples]
        return WeightedRandomSampler(weights, num_samples=total, replacement=True)


# ── Training functions ─────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for imgs, labels in tqdm(loader, desc="  Train", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        if scaler:
            with torch.cuda.amp.autocast():
                out = model(imgs)
                loss = criterion(out, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
        total_loss += loss.item()
        correct += (out.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / len(loader), correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels, all_probs = [], [], []
    for imgs, labels in tqdm(loader, desc="  Eval ", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        out = model(imgs)
        loss = criterion(out, labels)
        probs = torch.softmax(out, dim=1)
        total_loss += loss.item()
        preds = out.argmax(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())
    acc = correct / total
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0
    return total_loss / len(loader), acc, auc, all_preds, all_labels


def plot_training_curves(history: dict, save_dir: str):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Training History – Lung Cancer Detection", fontsize=14)

    for ax, metric, title in zip(
        axes,
        [("train_loss", "val_loss"), ("train_acc", "val_acc"), ("val_auc",)],
        ["Loss", "Accuracy", "AUC-ROC"],
    ):
        for key in metric:
            if key in history:
                ax.plot(history[key], label=key.replace("_", " ").title())
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curves.png"), dpi=100)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, save_dir: str):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Benign", "Malignant"],
                yticklabels=["Benign", "Malignant"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix – Test Set")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=100)
    plt.close()


# ── Main training loop ─────────────────────────────────────────────────────────
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Device: {device}")

    os.makedirs(args.save_dir, exist_ok=True)

    # Datasets
    train_ds = LIDCDataset(args.data_dir, "train", args.image_size)
    val_ds   = LIDCDataset(args.data_dir, "val",   args.image_size)
    test_ds  = LIDCDataset(args.data_dir, "test",  args.image_size)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              sampler=train_ds.get_sampler(), num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=4)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False, num_workers=4)

    # Model
    model = get_model(args.model, num_classes=2, pretrained=True).to(device)
    print(f"[Train] Model: {args.model} | Params: {sum(p.numel() for p in model.parameters()):,}")

    # Loss (weighted for imbalance)
    counts = np.array(train_ds.class_counts, dtype=np.float32)
    class_weights = torch.tensor(counts.sum() / (2 * counts)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Optimizer + scheduler
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    history = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "val_auc"]}
    best_val_auc = 0.0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device, scaler)
        val_loss, val_acc, val_auc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        for k, v in zip(history.keys(), [train_loss, train_acc, val_loss, val_acc, val_auc]):
            history[k].append(v)

        elapsed = time.time() - t0
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f}  Acc: {train_acc*100:.2f}% | "
              f"Val Loss: {val_loss:.4f}  Acc: {val_acc*100:.2f}%  AUC: {val_auc:.4f} | "
              f"Time: {elapsed:.1f}s")

        # Save best model
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            path = os.path.join(args.save_dir, "efficientnet_lung_best.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_auc": val_auc,
                "val_acc": val_acc,
                "args": vars(args),
            }, path)
            print(f"  ✓ Saved best model (AUC: {val_auc:.4f})")

    # Final test evaluation
    print("\n[Test] Evaluating on test set...")
    _, test_acc, test_auc, test_preds, test_labels = evaluate(model, test_loader, criterion, device)
    print(f"Test Accuracy: {test_acc*100:.2f}%  AUC: {test_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(test_labels, test_preds, target_names=["Benign", "Malignant"]))

    # Save artifacts
    plot_training_curves(history, args.save_dir)
    plot_confusion_matrix(test_labels, test_preds, args.save_dir)

    results = {"test_accuracy": test_acc, "test_auc": test_auc,
               "best_val_auc": best_val_auc, "history": history}
    with open(os.path.join(args.save_dir, "training_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[Done] All artifacts saved to {args.save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Lung Cancer Detection Model")
    parser.add_argument("--model",       default="efficientnet",
                        choices=["efficientnet", "cnn", "vit"])
    parser.add_argument("--data_dir",    default="./data/processed")
    parser.add_argument("--save_dir",    default="./saved_models")
    parser.add_argument("--image_size",  type=int, default=224)
    parser.add_argument("--batch_size",  type=int, default=32)
    parser.add_argument("--epochs",      type=int, default=50)
    parser.add_argument("--lr",          type=float, default=1e-4)
    parser.add_argument("--weight_decay",type=float, default=1e-5)
    args = parser.parse_args()
    train(args)
