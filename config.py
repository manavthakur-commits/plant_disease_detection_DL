"""Project configuration."""

import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(
    os.getenv(
        "PLANTDOC_DATA_DIR",
        str(ROOT_DIR / "data" / "PlantDoc-Dataset" / "train"),
    )
)
OUTPUT_DIR = ROOT_DIR / "outputs"

IMG_SIZE = 224
BATCH_SIZE = 64
NUM_WORKERS = 0
EPOCHS = 10
PATIENCE = 4
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
DROPOUT = 0.3
TRAIN_SPLIT = 0.8
VALIDATION_SPLIT = 0.1
RANDOM_SEED = 42
PRETRAINED = True
