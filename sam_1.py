import tifffile as tiff
import numpy as np
import matplotlib.pyplot as plt

# Load the TIFF file
oct_bscan = tiff.imread("161OD-0_B-scans.tiff")

# Check shape (typically [N_slices, H, W])
print("OCT B-scan shape:", oct_bscan.shape)

# Display a sample slice
plt.imshow(oct_bscan[218], cmap='gray')
plt.title("OCT B-scan Sample")
plt.show()

import torch
from segment_anything import sam_model_registry, SamPredictor

# Load the SAM 2 model
sam_checkpoint = "sam2.1_hiera_small.pt"  # Ensure you have the correct model file
device = "cpu"

# Initialize the model
sam = sam_model_registry["vit_b"](checkpoint=sam_checkpoint).to(device)
predictor = SamPredictor(sam)

import cv2

# Select an OCT slice (modify index as needed)
slice_index = 218  # Change to analyze different slices
image = oct_bscan[slice_index]

# Resize image if necessary (SAM expects RGB images)
image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

# Set the image in the predictor
predictor.set_image(image_rgb)

# Define a point for drusen segmentation (modify coordinates)
input_point = np.array([[250, 300]])  # Example coordinates
input_label = np.array([1])  # 1 for foreground segmentation

# Predict the mask
masks, scores, logits = predictor.predict(point_coords=input_point, point_labels=input_label)

# Display segmentation result
plt.figure(figsize=(8, 4))
plt.subplot(1, 2, 1)
plt.imshow(image, cmap="gray")
plt.scatter(input_point[:, 0], input_point[:, 1], color="red", marker="x")  # Show prompt
plt.title("Original OCT Slice")

plt.subplot(1, 2, 2)
plt.imshow(masks[0], cmap="jet", alpha=0.5)
plt.title("SAM Segmentation")
plt.show()
