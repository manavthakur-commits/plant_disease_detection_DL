"""Evaluate the saved checkpoint on the deterministic test split."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config import BATCH_SIZE, IMG_SIZE, OUTPUT_DIR, RANDOM_SEED
from dataset import get_dataloaders
from model import build_model


def main():
    checkpoint_path = OUTPUT_DIR / "best_model.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}. Run train.py first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    loaders, class_names = get_dataloaders(
        batch_size=BATCH_SIZE,
        seed=RANDOM_SEED,
        image_size=checkpoint.get("img_size", IMG_SIZE),
    )
    if checkpoint["class_names"] != class_names:
        raise ValueError(
            "Dataset class ordering differs from the saved model. "
            "Use the same dataset classes used during training."
        )

    model = build_model(
        len(class_names),
        pretrained=False,
        dropout=checkpoint.get("dropout", 0.3),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_targets = []
    all_predictions = []
    with torch.inference_mode():
        for images, targets in loaders["test"]:
            logits = model(images.to(device))
            all_predictions.extend(logits.argmax(dim=1).cpu().tolist())
            all_targets.extend(targets.tolist())

    labels = list(range(len(class_names)))
    accuracy = accuracy_score(all_targets, all_predictions)
    macro_precision = precision_score(
        all_targets,
        all_predictions,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    macro_recall = recall_score(
        all_targets,
        all_predictions,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    macro_f1 = f1_score(
        all_targets,
        all_predictions,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    report = classification_report(
        all_targets,
        all_predictions,
        labels=labels,
        target_names=class_names,
        zero_division=0,
    )
    matrix = confusion_matrix(all_targets, all_predictions, labels=labels)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "accuracy": accuracy,
                "macro_precision": macro_precision,
                "macro_recall": macro_recall,
                "macro_f1": macro_f1,
                "test_samples": len(all_targets),
                "class_names": class_names,
                "checkpoint_mtime_ns": checkpoint_path.stat().st_mtime_ns,
            },
            file,
            indent=2,
        )
    (OUTPUT_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    figure_width = max(12, len(class_names) * 0.38)
    figure, axis = plt.subplots(figsize=(figure_width, figure_width))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title="PlantDoc test confusion matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=90, ha="right", fontsize=7)
    plt.setp(axis.get_yticklabels(), fontsize=7)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=180)
    plt.close(figure)
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Test macro precision: {macro_precision:.4f}")
    print(f"Test macro recall: {macro_recall:.4f}")
    print(f"Test macro F1: {macro_f1:.4f}")
    print(f"Metrics saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
