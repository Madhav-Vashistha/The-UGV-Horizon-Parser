import os
import torch

# Project Name: The UGV Horizon Parser
# Core Architecture: FPN with ResNet18 Backbone
# Dataset Strategy: 5-class subset (Sky, Landscape, Trees, Rocks, Dry Grass)
# Primary Constraints: Inference < 50ms, IoU > 60

class Config:
    # --- Paths ---
    DATA_DIR = "data"  # Base directory for dataset
    TRAIN_IMG_DIR = os.path.join(DATA_DIR, "train", "images")
    TRAIN_MASK_DIR = os.path.join(DATA_DIR, "train", "masks")
    VAL_IMG_DIR = os.path.join(DATA_DIR, "val", "images")
    VAL_MASK_DIR = os.path.join(DATA_DIR, "val", "masks")
    
    CHECKPOINT_DIR = "checkpoints"
    BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "fpn_resnet18_best.pth")
    LOG_FILE = "segmentation_training.log"

    # --- Dataset Mapping ---
    # 5-class subset: Sky, Landscape, Trees, Rocks, Dry Grass
    CLASSES = ["Sky", "Landscape", "Trees", "Rocks", "Dry Grass"]
    # Assuming original indices from synthetic data might be different, 
    # we define a mapping to our target indices (0-4)
    # Background (everything else) will be mapped to 255 (ignored in loss)
    CLASS_MAP = {
        "Sky": 0,
        "Landscape": 1,
        "Trees": 2,
        "Rocks": 3,
        "Dry Grass": 4
    }
    
    NUM_CLASSES = len(CLASSES)
    IGNORE_INDEX = 255

    # --- Hyperparameters ---
    BATCH_SIZE = 16
    LEARNING_RATE = 1e-4
    NUM_EPOCHS = 50
    IMG_HEIGHT = 384
    IMG_WIDTH = 512
    RANDOM_SEED = 42

    # --- Hardware ---
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP = True  # Automatic Mixed Precision
    NUM_WORKERS = 4

    # --- Optimization / Constraints ---
    LATENCY_CONSTRAINT_MS = 50.0
    TARGET_IOU = 60.0

def setup_directories():
    """Create necessary directories if they don't exist."""
    os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)

if __name__ == "__main__":
    setup_directories()
    print("Configuration initialized.")
