import os
import argparse
import logging
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
import numpy as np
from tqdm import tqdm
import random

from config import Config, setup_directories
from dataset import get_dataloader
from model import get_model

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(Config.LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def set_seed(seed):
    """Ensure reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def calculate_iou(preds, labels, num_classes):
    """Calculates Mean Intersection over Union."""
    ious = []
    preds = torch.argmax(preds, dim=1).flatten()
    labels = labels.flatten()
    
    # Filter out ignore index
    mask = labels != Config.IGNORE_INDEX
    preds = preds[mask]
    labels = labels[mask]
    
    for cls in range(num_classes):
        intersection = ((preds == cls) & (labels == cls)).sum().item()
        union = ((preds == cls) | (labels == cls)).sum().item()
        if union == 0:
            ious.append(float('nan'))  # If class not present
        else:
            ious.append(intersection / union)
    
    return np.nanmean(ious)

def train_one_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    running_loss = 0.0
    iou_scores = []
    
    pbar = tqdm(loader, desc="Training")
    for images, masks in pbar:
        images, masks = images.to(device), masks.to(device)
        
        optimizer.zero_grad()
        
        with autocast(enabled=Config.USE_AMP):
            outputs = model(images)
            loss = criterion(outputs, masks)
            
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        running_loss += loss.item()
        iou = calculate_iou(outputs, masks, Config.NUM_CLASSES)
        iou_scores.append(iou)
        
        pbar.set_postfix(loss=loss.item(), iou=iou)
        
    return running_loss / len(loader), np.nanmean(iou_scores)

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    iou_scores = []
    
    with torch.no_grad():
        for images, masks in tqdm(loader, desc="Validation"):
            images, masks = images.to(device), masks.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            running_loss += loss.item()
            iou = calculate_iou(outputs, masks, Config.NUM_CLASSES)
            iou_scores.append(iou)
            
    return running_loss / len(loader), np.nanmean(iou_scores)

def main():
    parser = argparse.ArgumentParser(description="Train FPN for UGV Horizon Segmentation")
    parser.add_argument("--epochs", type=int, default=Config.NUM_EPOCHS)
    parser.add_argument("--lr", type=float, default=Config.LEARNING_RATE)
    args = parser.parse_args()

    setup_directories()
    set_seed(Config.RANDOM_SEED)
    
    logger.info("Initializing Training Pipeline...")
    
    # Data Loaders
    train_loader = get_dataloader(Config.TRAIN_IMG_DIR, Config.TRAIN_MASK_DIR, phase="train")
    val_loader = get_dataloader(Config.VAL_IMG_DIR, Config.VAL_MASK_DIR, phase="val")
    
    # Model, Optimizer, Loss
    model = get_model()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=Config.IGNORE_INDEX)
    scaler = GradScaler(enabled=Config.USE_AMP)
    
    best_iou = 0.0
    
    logger.info(f"Starting training on {Config.DEVICE} for {args.epochs} epochs...")
    
    for epoch in range(args.epochs):
        train_loss, train_iou = train_one_epoch(model, train_loader, optimizer, criterion, scaler, Config.DEVICE)
        val_loss, val_iou = validate(model, val_loader, criterion, Config.DEVICE)
        
        logger.info(f"Epoch {epoch+1}/{args.epochs} | "
                    f"Train Loss: {train_loss:.4f}, Train IoU: {train_iou:.4f} | "
                    f"Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}")
        
        # Save best model
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_iou': val_iou,
            }, Config.BEST_MODEL_PATH)
            logger.info(f"--- New best model saved with IoU: {best_iou:.4f} ---")

if __name__ == "__main__":
    main()
