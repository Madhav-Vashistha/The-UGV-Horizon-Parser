# The UGV Horizon Parser - Semantic Segmentation

A professional, production-ready semantic segmentation pipeline implementing a Feature Pyramid Network (FPN) for a 5-class subset of synthetic UGV horizon data.

## Project Overview
- **Architecture**: FPN with a ResNet18 backbone for high efficiency.
- **Classes**: Sky, Landscape, Trees, Rocks, Dry Grass.
- **Goal**: Achieve > 60 IoU with < 50ms inference latency.

## Key Features
- **Strict Performance Monitoring**: Measures latency per image using high-precision counters.
- **Dominance Filtering**: Includes logic to filter the dataset for scenes where target classes are most relevant.
- **Hardware Optimized**: Utilizes PyTorch Automatic Mixed Precision (AMP) for faster training and reduced memory footprint.
- **Modular Design**: Separated configuration, dataset handling, architecture, training, and testing logic.

## Environment Setup
1. Install dependencies:
   ```bash
   pip install torch torchvision numpy opencv-python albumentations matplotlib seaborn scikit-learn tqdm
   ```
2. Prepare the dataset in the following structure:
   ```text
   data/
   ├── train/
   │   ├── images/
   │   └── masks/
   └── val/
       ├── images/
       └── masks/
   ```

## Execution
### 1. Training
Run the training pipeline with optional hyperparameter overrides:
```bash
python train.py --epochs 50 --lr 0.0001
```
Metrics and progress are logged to `segmentation_training.log`.

### 2. Testing & Evaluation
Evaluate the best saved model for accuracy and latency:
```bash
python test.py
```
This script will output:
- Average inference latency (ms).
- Per-class and Mean IoU.
- A normalized confusion matrix saved as `confusion_matrix.png`.

## Optimization Strategy for <50ms Constraint
To ensure we meet the strict latency requirement, we use:
- **ResNet18 Backbone**: A lightweight but powerful feature extractor.
- **FPN Decoder**: Efficient multi-scale feature fusion without the heavy computational cost of larger architectures like DeepLabV3+.
- **Optimized Interpolation**: Using bilinear upsampling in the decoder for speed.

## Failure Case Analysis
The `test.py` script identifies classes with the lowest IoU and generates a confusion matrix to highlight where the model confuses similar textures (e.g., Rocks vs Dry Grass). Failure cases are typically characterized by:
- Edge cases where "Dry Grass" and "Landscape" overlap significantly.
- Distant "Trees" being misclassified as "Landscape" due to resolution loss.
