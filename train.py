"""Train EfficientNet-B0 on the configured leaf-disease dataset."""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from config import (
    BATCH_SIZE,
    EPOCHS,
    DROPOUT,
    IMG_SIZE,
    LABEL_SMOOTHING,
    LEARNING_RATE,
    OUTPUT_DIR,
    PATIENCE,
    RANDOM_SEED,
    WEIGHT_DECAY,
)
from dataset import get_dataloaders, seed_everything
from model import build_model


def _run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    total = 0
    amp_enabled = device.type == "cuda"

    progress = tqdm(loader, leave=False, desc="train" if training else "validation")
    for images, labels in progress:
        images = images.to(device, non_blocking=amp_enabled)
        labels = labels.to(device, non_blocking=amp_enabled)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_size
        progress.set_postfix(loss=f"{total_loss / total:.4f}")

    if total == 0:
        raise RuntimeError("A data loader yielded no samples.")
    return total_loss / total, correct / total


def _save_curves(history, output_path: Path):
    epochs = range(1, len(history["train_loss"]) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["validation_loss"], label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(epochs, history["train_accuracy"], label="Train")
    axes[1].plot(epochs, history["validation_accuracy"], label="Validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main():
    seed_everything(RANDOM_SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    loaders, class_names = get_dataloaders(batch_size=BATCH_SIZE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    history = {
        "train_loss": [],
        "validation_loss": [],
        "train_accuracy": [],
        "validation_accuracy": [],
    }
    best_loss = math.inf
    epochs_without_improvement = 0
    checkpoint_path = OUTPUT_DIR / "best_model.pt"

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_accuracy = _run_epoch(
            model, loaders["train"], criterion, device, optimizer, scaler
        )
        validation_loss, validation_accuracy = _run_epoch(
            model, loaders["validation"], criterion, device
        )
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)
        history["train_accuracy"].append(train_accuracy)
        history["validation_accuracy"].append(validation_accuracy)
        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"train loss {train_loss:.4f}, accuracy {train_accuracy:.4f} | "
            f"validation loss {validation_loss:.4f}, accuracy {validation_accuracy:.4f}"
        )

        if validation_loss < best_loss:
            best_loss = validation_loss
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "img_size": IMG_SIZE,
                    "dropout": DROPOUT,
                    "best_validation_loss": best_loss,
                    "epoch": epoch,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print(f"Early stopping after {epoch} epochs.")
                break

    with (OUTPUT_DIR / "history.json").open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)
    _save_curves(history, OUTPUT_DIR / "training_curves.png")
    print(f"Best checkpoint saved to {checkpoint_path}")


if __name__ == "__main__":
    main()
