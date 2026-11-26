"""Grad-CAM implementation for EfficientNet-B0."""

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image

from config import IMG_SIZE
from dataset import get_transforms


def preprocess_image(image: Image.Image, image_size: int = IMG_SIZE):
    """Convert a PIL image to a normalized model input tensor."""
    _, eval_transform = get_transforms(image_size)
    return eval_transform(image.convert("RGB")).unsqueeze(0)


def grad_cam(model, input_tensor, target_class: int = None):
    """Return the predicted class, probabilities, and normalized Grad-CAM map."""
    activations = []
    gradients = []
    target_layer = model.features[-1]

    def capture_activations(_module, _inputs, output):
        activations.append(output)
        output.register_hook(gradients.append)

    handle = target_layer.register_forward_hook(capture_activations)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(input_tensor)
        predicted_class = int(logits.argmax(dim=1).item())
        class_index = predicted_class if target_class is None else target_class
        if not 0 <= class_index < logits.shape[1]:
            raise ValueError(f"target_class must be between 0 and {logits.shape[1] - 1}.")
        logits[0, class_index].backward()

        feature_maps = activations[0]
        channel_weights = gradients[0].mean(dim=(2, 3), keepdim=True)
        cam = (channel_weights * feature_maps).sum(dim=1, keepdim=True).relu()
        cam = functional.interpolate(
            cam,
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        cam = cam.detach().cpu().numpy()
        maximum = float(cam.max())
        if maximum > 0:
            cam /= maximum
        probabilities = torch.softmax(logits.detach(), dim=1)[0].cpu()
        return predicted_class, probabilities, cam.astype(np.float32)
    finally:
        handle.remove()


def create_explanation(model, image: Image.Image, target_class: int = None, image_size: int = IMG_SIZE):
    """Generate an explanation for a PIL image using the model's device."""
    model.eval()
    device = next(model.parameters()).device
    input_tensor = preprocess_image(image, image_size).to(device)
    predicted_class, probabilities, cam = grad_cam(model, input_tensor, target_class)
    cam = functional.interpolate(
        torch.from_numpy(cam)[None, None],
        size=(image.height, image.width),
        mode="bilinear",
        align_corners=False,
    )[0, 0].numpy()
    return predicted_class, probabilities, cam
