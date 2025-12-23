# Breast Cancer Tumor Segmentation using U-Net

This project implements a U-Net–based deep learning model for breast cancer tumor segmentation. The goal is to perform pixel-level classification on breast images to identify and localize tumor regions automatically.

The full pipeline — from data loading and preprocessing to model training, evaluation, and visualization — is implemented in a Jupyter Notebook.

## Project Overview

Accurate tumor segmentation is a critical task in medical imaging, supporting diagnosis, treatment planning, and disease monitoring. In this project, a U-Net convolutional neural network is trained to segment tumor regions from breast images using corresponding ground-truth masks.

Key components include:

- Image–mask dataset organization

- Image preprocessing and normalization

- U-Net model construction

- Model training and evaluation

- Visualization of predicted segmentation masks

## Repository Structure
```
breast-cancer-unet/
├── mask/                      # Ground truth segmentation masks
├── no_mask/                   # Original breast images
├── masked_images/             # Organized image–mask pairs
├── notebook.ipynb             # Model training and evaluation notebook
├── organize_folder.py         # Script to organize dataset structure
├── README.md                  # Project documentation
└── LICENSE                    # Apache 2.0 license
```

## Dataset

The dataset consists of:

- Raw breast images (no_mask/)

- Binary tumor masks (mask/) indicating tumor regions

- Processed image–mask pairs (masked_images/) used for training

The organize_folder.py script helps align images with their corresponding masks to ensure correct pairing during training.

## Notebook Workflow (notebook.ipynb)

The notebook contains the full segmentation pipeline:

1. Data Loading & Visualization
   - Load breast images and corresponding tumor masks
   - Visualize samples to verify correct alignment

2. Data Preprocessing
   - Resize images to a uniform shape
   - Normalize pixel values
   - Convert masks to binary format

3. Model Architecture (U-Net)
   The U-Net architecture consists of:
   - Encoder (contracting path): captures spatial context
   - Decoder (expanding path): restores spatial resolution
   - Skip connections: preserve fine-grained details
   - The model outputs a pixel-wise probability map indicating tumor presence.

4. Training
   - Optimizer: Adam
   - Loss function: Binary Cross-Entropy
   - Metrics: Accuracy (can be extended to Dice / IoU)

5. Evaluation & Visualization
   - Evaluate model performance on validation/test data
   - Visualize predicted masks against ground truth masks

## Requirements

Install the required Python packages:
```
pip install numpy pandas matplotlib tensorflow keras scikit-learn pillow
```

## Running the Project

Clone the repository:

``` git clone https://github.com/JohnKang0720/breast-cancer-unet.git
cd breast-cancer-unet
```

Launch the notebook:
```
jupyter notebook notebook.ipynb
```


Run all cells to train and evaluate the U-Net model.

## Results

The trained U-Net model produces segmentation masks that highlight tumor regions in breast images. Results can be visually inspected by comparing:

- Original image

- Ground truth mask

- Predicted mask

## Possible Improvements
1. Add segmentation-specific metrics (Dice coefficient, IoU)
2. Apply data augmentation to improve generalization
3. Experiment with advanced architectures (UNet++, Attention U-Net)
4. Save trained model weights for reuse or deployment

## License

This project is licensed under the Apache License 2.0.
