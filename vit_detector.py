"""
Vision Transformer (ViT-B/16) Detector for AI-Generated vs Real Image Classification
====================================================================================
Architecture: Vision Transformer (ViT-B/16, ImageNet-1K Pretrained)
Domain: Spatial Surface Forensics (Comparison against ResNet50 CNN baseline)
Benchmark: Leave-One-Generator-Out (Held-out: imagenet_ai_0419_biggan)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ViT_B_16_Weights, vit_b_16
from tqdm import tqdm

IMG_SIZE = 224
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 1e-4
GRAD_CLIP_NORM = 1.0
EARLY_STOPPING_PATIENCE = 3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"


class AIGeneratedImageDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        image = Image.open(row["path"]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(float(row["label"]), dtype=torch.float32)


NORM = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=5),
    transforms.ToTensor(),
    NORM,
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    NORM,
])


def make_loader(df, transform, batch_size, workers, shuffle):
    return DataLoader(
        AIGeneratedImageDataset(df, transform),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=USE_AMP,
    )


def build_vit_model(pretrained=True, dropout=0.3):
    weights = ViT_B_16_Weights.DEFAULT if pretrained else None
    model = vit_b_16(weights=weights)
    # Replace default 1000-class head with binary classification head (768 -> 1)
    in_features = model.heads.head.in_features
    model.heads = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, 1)
    )
    return model.to(DEVICE)


def train_one_epoch(model, loader, criterion, optimizer, scaler, scheduler=None):
    model.train()
    running_loss, total, correct = 0.0, 0, 0

    bar = tqdm(loader, desc="Training ViT", leave=False)
    for images, labels in bar:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True).view(-1)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            logits = model(images).view(-1)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
        scaler.step(optimizer)
        scaler.update()

        n = images.size(0)
        running_loss += loss.item() * n
        total += n
        preds = (torch.sigmoid(logits) >= 0.5).float()
        correct += (preds == labels).sum().item()
        bar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct/total:.4f}")

    if scheduler is not None:
        scheduler.step()

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate_dataset(model, loader, criterion=None, desc="Evaluating"):
    model.eval()
    running_loss, total, correct = 0.0, 0, 0
    labels_all, probs_all = [], []

    bar = tqdm(loader, desc=desc, leave=False)
    for images, labels in bar:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True).view(-1)

        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            logits = model(images).view(-1)
            if criterion is not None:
                loss = criterion(logits, labels)
                running_loss += loss.item() * images.size(0)

        probs = torch.sigmoid(logits).float().cpu().numpy()
        probs_all.extend(probs)
        labels_all.extend(labels.cpu().numpy())

        total += images.size(0)
        preds = (probs >= 0.5).astype(float)
        correct += (preds == labels.cpu().numpy()).sum()
        if criterion is not None:
            bar.set_postfix(loss=f"{running_loss/total:.4f}", acc=f"{correct/total:.4f}")

    avg_loss = (running_loss / total) if criterion is not None else 0.0
    accuracy = correct / total

    y_true = np.array(labels_all).astype(int)
    y_prob = np.array(probs_all)
    y_pred = (y_prob >= 0.5).astype(int)

    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    # Class 0: Real / Nature, Class 1: AI / Fake
    prec_real = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    rec_real = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    f1_real = f1_score(y_true, y_pred, pos_label=0, zero_division=0)

    prec_fake = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec_fake = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1_fake = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

    try:
        roc_auc = roc_auc_score(y_true, y_prob)
    except Exception:
        roc_auc = 0.5
    try:
        pr_auc = average_precision_score(y_true, y_prob)
    except Exception:
        pr_auc = 0.5

    cm = confusion_matrix(y_true, y_pred)

    metrics = {
        "sample_count": int(total),
        "loss": float(avg_loss),
        "accuracy": float(accuracy),
        "macro_f1": float(f1_macro),
        "macro_precision": float(prec_macro),
        "macro_recall": float(rec_macro),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "real_precision": float(prec_real),
        "real_recall": float(rec_real),
        "real_f1": float(f1_real),
        "fake_precision": float(prec_fake),
        "fake_recall": float(rec_fake),
        "fake_f1": float(f1_fake),
        "confusion_matrix": cm.tolist(),
        "y_true": y_true,
        "y_prob": y_prob,
        "y_pred": y_pred,
    }
    return metrics


def plot_curves(history, save_path):
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_acc = [h["train_accuracy"] * 100 for h in history]
    val_acc = [h["val_accuracy"] * 100 for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=150)

    ax1.plot(epochs, train_loss, "o-", label="Train Loss", color="#3b82f6", linewidth=2)
    ax1.plot(epochs, val_loss, "s-", label="Val Loss", color="#ef4444", linewidth=2)
    ax1.set_title("ViT-B/16: Loss Progression", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Binary Cross-Entropy Loss", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(frameon=True)

    ax2.plot(epochs, train_acc, "o-", label="Train Accuracy", color="#10b981", linewidth=2)
    ax2.plot(epochs, val_acc, "s-", label="Val Accuracy", color="#8b5cf6", linewidth=2)
    ax2.set_title("ViT-B/16: Accuracy Progression (%)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Accuracy (%)", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(frameon=True)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def run_pipeline(held_out="imagenet_ai_0419_biggan", epochs=5, batch_size=32, workers=0):
    split_dir = Path("metadata/logo_splits")
    train_csv = split_dir / f"{held_out}_train.csv"
    val_csv = split_dir / f"{held_out}_val.csv"
    test_csv = split_dir / f"{held_out}_test.csv"

    if not train_csv.exists() or not val_csv.exists() or not test_csv.exists():
        sys.exit(f"Split CSVs for {held_out} not found in {split_dir}")

    output_dir = Path("results/vit") / held_out
    ckpt_dir = Path("checkpoints/vit") / held_out
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "best_model.pt"

    print("=" * 80)
    print(" VISION TRANSFORMER (ViT-B/16) FORENSIC DETECTOR TRAINING & BENCHMARK ")
    print("=" * 80)
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"AMP: {USE_AMP} | Batch Size: {batch_size} | Epochs: {epochs} | Workers: {workers}")
    print(f"Held-out Generator: {held_out}")

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    test_df = pd.read_csv(test_csv)

    print(f"Dataset Counts -> Train: {len(train_df):,} | Val: {len(val_df):,} | Test (Held-out): {len(test_df):,}")
    print("=" * 80)

    train_loader = make_loader(train_df, train_transform, batch_size, workers, shuffle=True)
    val_loader = make_loader(val_df, eval_transform, batch_size, workers, shuffle=False)
    test_loader = make_loader(test_df, eval_transform, batch_size, workers, shuffle=False)

    model = build_vit_model(pretrained=True, dropout=0.3)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    best_val_loss = float("inf")
    best_epoch = 0
    patience = 0
    history = []

    print("\n--- PHASE 1: TRAINING & VALIDATION ---")
    total_start = time.time()
    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, scheduler)
        val_metrics = evaluate_dataset(model, val_loader, criterion, desc=f"Val Ep {epoch}")
        ep_time = time.time() - ep_start

        va_loss = val_metrics["loss"]
        va_acc = val_metrics["accuracy"]
        lr_current = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {tr_loss:.4f}  Acc: {tr_acc*100:6.2f}% | "
            f"Val Loss: {va_loss:.4f}  Acc: {va_acc*100:6.2f}% | "
            f"LR: {lr_current:.2e} | Time: {ep_time:.1f}s ({ep_time/60:.2f}m)"
        )

        history.append({
            "epoch": epoch,
            "train_loss": float(tr_loss),
            "train_accuracy": float(tr_acc),
            "val_loss": float(va_loss),
            "val_accuracy": float(va_acc),
            "val_macro_f1": float(val_metrics["macro_f1"]),
            "val_roc_auc": float(val_metrics["roc_auc"]),
            "lr": float(lr_current),
            "epoch_time_seconds": float(ep_time),
        })

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_epoch = epoch
            patience = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": float(va_loss),
                "val_accuracy": float(va_acc),
                "val_macro_f1": float(val_metrics["macro_f1"]),
                "val_roc_auc": float(val_metrics["roc_auc"]),
                "held_out_generator": held_out,
                "architecture": "vit_b_16",
            }, ckpt_path)
            print(f"  >>> Checkpoint saved! Best Val Loss: {va_loss:.4f} (Acc: {va_acc*100:.2f}%)")
        else:
            patience += 1
            print(f"  >>> No improvement ({patience}/{EARLY_STOPPING_PATIENCE})")
            if patience >= EARLY_STOPPING_PATIENCE:
                print("Early stopping threshold reached. Stopping training.")
                break

    total_train_time = time.time() - total_start
    print(f"\nTraining completed in {total_train_time/60:.2f} minutes. Best Epoch: {best_epoch}")

    # Save training history
    with open(output_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    plot_curves(history, output_dir / "training_progression.png")
    print(f"Saved training history and plots to {output_dir}")

    # --- PHASE 2: FINAL VALIDATION EVALUATION (using best model) ---
    print("\n--- PHASE 2: VALIDATION SET FINAL BENCHMARK ---")
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    val_res = evaluate_dataset(model, val_loader, criterion, desc="Final Val Eval")
    print(f"Validation Accuracy: {val_res['accuracy']*100:.2f}% | Macro F1: {val_res['macro_f1']:.4f} | ROC-AUC: {val_res['roc_auc']:.4f}")
    print(f"Real Precision/Recall: {val_res['real_precision']*100:.2f}% / {val_res['real_recall']*100:.2f}%")
    print(f"Fake Precision/Recall: {val_res['fake_precision']*100:.2f}% / {val_res['fake_recall']*100:.2f}%")
    print("Confusion Matrix:\n", np.array(val_res["confusion_matrix"]))

    # --- PHASE 3: UNSEEN HELD-OUT TEST EVALUATION ---
    print(f"\n--- PHASE 3: UNSEEN HELD-OUT TEST BENCHMARK ({held_out}) ---")
    test_res = evaluate_dataset(model, test_loader, criterion, desc="Test Eval")
    print(f"Test Accuracy: {test_res['accuracy']*100:.2f}% | Macro F1: {test_res['macro_f1']:.4f} | ROC-AUC: {test_res['roc_auc']:.4f}")
    print(f"Real Precision/Recall: {test_res['real_precision']*100:.2f}% / {test_res['real_recall']*100:.2f}%")
    print(f"Fake Precision/Recall: {test_res['fake_precision']*100:.2f}% / {test_res['fake_recall']*100:.2f}%")
    print("Confusion Matrix:\n", np.array(test_res["confusion_matrix"]))
    print("\nClassification Report:\n", classification_report(
        test_res["y_true"], test_res["y_pred"], target_names=["Real", "AI"], digits=4
    ))

    # Save test predictions CSV
    preds_df = test_df.copy()
    preds_df["probability_ai"] = test_res["y_prob"]
    preds_df["prediction"] = test_res["y_pred"]
    preds_df["prediction_name"] = np.where(test_res["y_pred"] == 1, "ai", "nature")
    preds_df.to_csv(output_dir / "test_predictions.csv", index=False)

    # Save detailed JSON metrics
    metrics_summary = {
        "model_architecture": "Vision Transformer (ViT-B/16)",
        "held_out_generator": held_out,
        "best_epoch": int(best_epoch),
        "total_training_time_seconds": float(total_train_time),
        "validation_benchmark": {
            "sample_count": val_res["sample_count"],
            "loss": val_res["loss"],
            "accuracy": val_res["accuracy"],
            "macro_f1": val_res["macro_f1"],
            "macro_precision": val_res["macro_precision"],
            "macro_recall": val_res["macro_recall"],
            "roc_auc": val_res["roc_auc"],
            "pr_auc": val_res["pr_auc"],
            "real_precision": val_res["real_precision"],
            "real_recall": val_res["real_recall"],
            "real_f1": val_res["real_f1"],
            "fake_precision": val_res["fake_precision"],
            "fake_recall": val_res["fake_recall"],
            "fake_f1": val_res["fake_f1"],
            "confusion_matrix": val_res["confusion_matrix"],
        },
        "held_out_test_benchmark": {
            "sample_count": test_res["sample_count"],
            "loss": test_res["loss"],
            "accuracy": test_res["accuracy"],
            "macro_f1": test_res["macro_f1"],
            "macro_precision": test_res["macro_precision"],
            "macro_recall": test_res["macro_recall"],
            "roc_auc": test_res["roc_auc"],
            "pr_auc": test_res["pr_auc"],
            "real_precision": test_res["real_precision"],
            "real_recall": test_res["real_recall"],
            "real_f1": test_res["real_f1"],
            "fake_precision": test_res["fake_precision"],
            "fake_recall": test_res["fake_recall"],
            "fake_f1": test_res["fake_f1"],
            "confusion_matrix": test_res["confusion_matrix"],
        }
    }

    with open(output_dir / "vit_metrics_summary.json", "w") as f:
        json.dump(metrics_summary, f, indent=2)

    print("\nPipeline finished successfully! All artifacts saved in:", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and Evaluate ViT-B/16 on AI Image Detection")
    parser.add_argument("--held-out", default="imagenet_ai_0419_biggan", help="Held-out generator for testing")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers")
    args = parser.parse_args()

    run_pipeline(held_out=args.held_out, epochs=args.epochs, batch_size=args.batch_size, workers=args.workers)
