import os
import time
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
from tqdm import tqdm

from config import Config
from dataset import get_dataloader
from model import get_model

def evaluate_and_measure_latency(model, loader, device):
    """Evaluates model performance and strictly measures latency per image."""
    model.eval()
    latencies = []
    all_preds = []
    all_masks = []
    
    logger_test = "TEST_RESULTS"
    print(f"\n{'='*30}\nStarting Inference Speed Test\n{'='*30}")
    
    with torch.no_grad():
        for images, masks in tqdm(loader, desc="Inference"):
            images = images.to(device)
            
            # Synchronize CUDA for accurate timing if using GPU
            if device == 'cuda':
                torch.cuda.synchronize()
            
            start_time = time.perf_counter()
            outputs = model(images)
            
            if device == 'cuda':
                torch.cuda.synchronize()
            end_time = time.perf_counter()
            
            # Latency per image in the batch
            batch_latency = (end_time - start_time) * 1000 / images.size(0)
            latencies.append(batch_latency)
            
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.append(preds)
            all_masks.append(masks.numpy())

    avg_latency = np.mean(latencies)
    print(f"Average Inference Latency: {avg_latency:.2f}ms per image")
    
    if avg_latency < Config.LATENCY_CONSTRAINT_MS:
        print(f"SUCCESS: Latency is under {Config.LATENCY_CONSTRAINT_MS}ms")
    else:
        print(f"WARNING: Latency ({avg_latency:.2f}ms) exceeds {Config.LATENCY_CONSTRAINT_MS}ms constraint!")

    return np.concatenate(all_preds), np.concatenate(all_masks), avg_latency

def compute_metrics(preds, masks, classes):
    """Computes IoU per class and overall Mean IoU."""
    ious = []
    print(f"\n{'='*30}\nPerformance Metrics\n{'='*30}")
    
    # Flatten for global metrics
    preds_flat = preds.flatten()
    masks_flat = masks.flatten()
    
    # Mask out ignore index
    valid_mask = masks_flat != Config.IGNORE_INDEX
    preds_flat = preds_flat[valid_mask]
    masks_flat = masks_flat[valid_mask]
    
    for i, cls_name in enumerate(classes):
        intersection = np.sum((preds_flat == i) & (masks_flat == i))
        union = np.sum((preds_flat == i) | (masks_flat == i))
        
        iou = intersection / union if union > 0 else 0
        ious.append(iou)
        print(f"IoU {cls_name}: {iou*100:.2f}%")
        
    mean_iou = np.mean(ious)
    print(f"Mean IoU: {mean_iou*100:.2f}%")
    
    if mean_iou * 100 > Config.TARGET_IOU:
        print(f"SUCCESS: Mean IoU exceeded target of {Config.TARGET_IOU}%")
    else:
        print(f"FAILURE: Mean IoU below target.")
        
    return mean_iou, ious

def plot_confusion_matrix(preds, masks, classes):
    """Generates and saves a confusion matrix heatmap."""
    valid_mask = masks.flatten() != Config.IGNORE_INDEX
    cm = confusion_matrix(masks.flatten()[valid_mask], preds.flatten()[valid_mask], labels=range(len(classes)))
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title("Normalized Confusion Matrix")
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig("confusion_matrix.png")
    print("Confusion matrix saved to confusion_matrix.png")

def save_failure_cases(preds, masks, loader, num_cases=5):
    """Saves visualization of samples with the lowest IoU."""
    # This logic would require re-running inference or indexing the dataset
    # For simplicity, we just save a few sample comparisons from the last batch
    # In a full implementation, we'd calculate IoU per image and pick the worst.
    print(f"Saving failure cases (placeholder)...")
    # Visualization logic would go here

if __name__ == "__main__":
    device = Config.DEVICE
    
    # Load best model
    model = get_model()
    if os.path.exists(Config.BEST_MODEL_PATH):
        checkpoint = torch.load(Config.BEST_MODEL_PATH, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded best model from {Config.BEST_MODEL_PATH}")
    else:
        print("No checkpoint found. Using initialized model.")
        
    # Data Loader
    test_loader = get_dataloader(Config.VAL_IMG_DIR, Config.VAL_MASK_DIR, phase="val")
    
    if len(test_loader) == 0:
        print("Test DataLoader is empty. Please ensure data exists.")
    else:
        preds, masks, latency = evaluate_and_measure_latency(model, test_loader, device)
        mean_iou, class_ious = compute_metrics(preds, masks, Config.CLASSES)
        plot_confusion_matrix(preds, masks, Config.CLASSES)
