"""Classify one leaf image and save its Grad-CAM visualisation."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image

from config import IMG_SIZE, OUTPUT_DIR
from explain import create_explanation
from model import build_model


def load_checkpoint(checkpoint_path: Path, device: torch.device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}. Run train.py first.")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    class_names = checkpoint["class_names"]
    model = build_model(
        len(class_names),
        pretrained=False,
        dropout=checkpoint.get("dropout", 0.3),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, class_names, checkpoint.get("img_size", IMG_SIZE)


def save_explanation(image, cam, output_path: Path):
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].imshow(image)
    axes[0].set_title("Input")
    axes[1].imshow(cam, cmap="jet", vmin=0, vmax=1)
    axes[1].set_title("Grad-CAM")
    axes[2].imshow(image)
    axes[2].imshow(cam, cmap="jet", alpha=0.4, vmin=0, vmax=1)
    axes[2].set_title("Overlay")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to a leaf image")
    parser.add_argument("--target", type=int, help="Class index to explain instead of the prediction")
    parser.add_argument("--checkpoint", type=Path, default=OUTPUT_DIR / "best_model.pt")
    parser.add_argument("--output", type=Path, help="Output figure path (defaults to outputs/<image>_gradcam.png)")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names, image_size = load_checkpoint(args.checkpoint, device)
    image = Image.open(args.image).convert("RGB")
    predicted_class, probabilities, cam = create_explanation(
        model,
        image,
        target_class=args.target,
        image_size=image_size,
    )

    top_count = min(3, len(class_names))
    top_probabilities, top_indices = probabilities.topk(top_count)
    for probability, class_index in zip(top_probabilities.tolist(), top_indices.tolist()):
        print(f"{class_names[class_index]}: {probability:.4f}")
    print(f"Predicted class: {class_names[predicted_class]}")
    if args.target is not None:
        print(f"Explained class: {class_names[args.target]}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = args.output or OUTPUT_DIR / f"{args.image.stem}_gradcam.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_explanation(image, cam, output_path)
    print(f"Explanation saved to {output_path}")


if __name__ == "__main__":
    main()
