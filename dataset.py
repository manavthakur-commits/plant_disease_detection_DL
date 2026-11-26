"""PlantDoc transforms, deterministic stratified splits, and loaders."""

import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from config import (
    BATCH_SIZE,
    DATA_DIR,
    IMG_SIZE,
    NUM_WORKERS,
    RANDOM_SEED,
    TRAIN_SPLIT,
    VALIDATION_SPLIT,
)


def seed_everything(seed: int = RANDOM_SEED) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_transforms(image_size: int = IMG_SIZE) -> Tuple[transforms.Compose, transforms.Compose]:
    """Return augmentation and evaluation transforms."""
    normalization = transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.15,
                hue=0.05,
            ),
            transforms.ToTensor(),
            normalization,
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalization,
        ]
    )
    return train_transform, eval_transform


def _stratified_indices(
    targets: List[int],
    seed: int,
    train_split: float,
    validation_split: float,
) -> Tuple[List[int], List[int], List[int]]:
    """Split indices while preserving each class's proportions."""
    if not 0 < train_split < 1:
        raise ValueError("train_split must be between 0 and 1.")
    if not 0 < validation_split < 1:
        raise ValueError("validation_split must be between 0 and 1.")
    if train_split + validation_split >= 1:
        raise ValueError("train_split + validation_split must be less than 1.")

    indices = np.arange(len(targets))
    train_indices, remainder_indices = train_test_split(
        indices,
        train_size=train_split,
        random_state=seed,
        stratify=targets,
    )
    remainder_targets = np.asarray(targets)[remainder_indices]
    remainder_validation_fraction = validation_split / (1 - train_split)
    validation_indices, test_indices = train_test_split(
        remainder_indices,
        test_size=1 - remainder_validation_fraction,
        random_state=seed,
        stratify=remainder_targets,
    )
    return (
        train_indices.tolist(),
        validation_indices.tolist(),
        test_indices.tolist(),
    )


def get_dataloaders(
    data_dir=DATA_DIR,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    seed: int = RANDOM_SEED,
    train_split: float = TRAIN_SPLIT,
    validation_split: float = VALIDATION_SPLIT,
    image_size: int = IMG_SIZE,
) -> Tuple[Dict[str, DataLoader], List[str]]:
    """Build train, validation, and test loaders with shared class ordering."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}. "
            "Set DATA_DIR in config.py to the PlantDoc training directory."
        )

    train_transform, eval_transform = get_transforms(image_size)
    train_dataset = datasets.ImageFolder(data_dir, transform=train_transform)
    eval_dataset = datasets.ImageFolder(data_dir, transform=eval_transform)
    if train_dataset.classes != eval_dataset.classes:
        raise RuntimeError("Training and evaluation datasets have different class ordering.")

    train_indices, validation_indices, test_indices = _stratified_indices(
        train_dataset.targets,
        seed,
        train_split,
        validation_split,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)

    loaders = {
        "train": DataLoader(
            Subset(train_dataset, train_indices),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            generator=generator,
        ),
        "validation": DataLoader(
            Subset(eval_dataset, validation_indices),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "test": DataLoader(
            Subset(eval_dataset, test_indices),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
    }
    return loaders, train_dataset.classes
