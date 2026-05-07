import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import logging
from config import Config

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class UGVDataset(Dataset):
    """
    Robust PyTorch Dataset for UGV Horizon Segmentation.
    Handles image loading, mask mapping, and filtering for class dominance.
    """
    def __init__(self, img_dir, mask_dir, transforms=None, filter_dominance=True):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transforms = transforms
        self.images = []
        
        # Initial scan of directory
        all_images = [f for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if filter_dominance:
            logger.info("Filtering images for dominance of target classes...")
            self.images = self._filter_images(all_images)
            logger.info(f"Filtered {len(all_images)} down to {len(self.images)} dominant images.")
        else:
            self.images = all_images

    def _filter_images(self, image_list):
        """
        Filters images where the 5 target classes dominate (> 70% of pixels).
        Note: In a real scenario, this might be pre-calculated to save time.
        """
        filtered = []
        for img_name in image_list:
            mask_path = os.path.join(self.mask_dir, img_name.replace(".jpg", ".png")) # Assuming masks are png
            if not os.path.exists(mask_path):
                continue
                
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            
            # Count pixels belonging to our 5 target classes
            # This logic depends on the original dataset mapping. 
            # Here we assume the mask values are already mapped or we check for specific values.
            # For simplicity, let's assume classes 0-4 are our targets.
            target_pixel_count = np.sum(np.isin(mask, list(Config.CLASS_MAP.values())))
            total_pixels = mask.size
            
            if (target_pixel_count / total_pixels) > 0.7:
                filtered.append(img_name)
        
        return filtered

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name.replace(".jpg", ".png"))
        
        try:
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            if image is None or mask is None:
                raise ValueError(f"Corrupted image or mask: {img_name}")
                
            # Remap mask values if necessary to 0-4 and 255
            # This is a placeholder for actual mapping logic based on dataset specifics
            # For this implementation, we assume masks are already 0-4 or we map them here.
            
            if self.transforms:
                augmented = self.transforms(image=image, mask=mask)
                image = augmented['image']
                mask = augmented['mask']
            
            return image, mask.long()
            
        except Exception as e:
            logger.error(f"Error loading sample {img_name}: {e}")
            # Return a blank sample or handle gracefully
            dummy_img = torch.zeros((3, Config.IMG_HEIGHT, Config.IMG_WIDTH))
            dummy_mask = torch.zeros((Config.IMG_HEIGHT, Config.IMG_WIDTH))
            return dummy_img, dummy_mask.long()

def get_transforms(phase="train"):
    """Returns augmentation pipeline based on phase."""
    if phase == "train":
        return A.Compose([
            A.Resize(Config.IMG_HEIGHT, Config.IMG_WIDTH),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(Config.IMG_HEIGHT, Config.IMG_WIDTH),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])

def get_dataloader(img_dir, mask_dir, phase="train", filter_dominance=True):
    """Creates a DataLoader for the specified phase."""
    transforms = get_transforms(phase)
    dataset = UGVDataset(img_dir, mask_dir, transforms, filter_dominance=filter_dominance)
    
    return DataLoader(
        dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=(phase == "train"),
        num_workers=Config.NUM_WORKERS,
        pin_memory=True
    )

if __name__ == "__main__":
    # Test DataLoader setup
    logger.info("Testing Dataset and DataLoader...")
    # These paths are placeholders until the dataset is actually present
    if os.path.exists(Config.TRAIN_IMG_DIR):
        train_loader = get_dataloader(Config.TRAIN_IMG_DIR, Config.TRAIN_MASK_DIR)
        logger.info(f"DataLoader initialized with {len(train_loader.dataset)} samples.")
    else:
        logger.warning(f"Data directory {Config.TRAIN_IMG_DIR} not found. Skipping test.")
