#  Drusen Segmentation using SAM2 (Meta AI)

A medical imaging project leveraging **Meta’s Segment Anything Model (SAM2)** for automatic segmentation
of **drusen** in retinal OCT B-scan slices.

##  Overview
- Loads volumetric **retinal OCT** data (`.tiff`)  
- Uses **SAM2 ViT-B** checkpoint (`sam2.1_hiera_small.pt`)  
- Performs **prompt-based segmentation** of drusen  
- Visualizes segmentation masks overlayed on B-scans  

##  Stack
Python · PyTorch · OpenCV · SAM2 · Matplotlib · Tifffile

##  Sample Code
```python
from segment_anything import sam_model_registry, SamPredictor
import tifffile as tiff, cv2, numpy as np, matplotlib.pyplot as plt

oct = tiff.imread("161OD-0_B-scans.tiff")[218]
image = cv2.cvtColor(oct, cv2.COLOR_GRAY2RGB)

sam = sam_model_registry["vit_b"](checkpoint="sam2.1_hiera_small.pt").to("cpu")
predictor = SamPredictor(sam)
predictor.set_image(image)

point = np.array([[250, 300]])
mask, _, _ = predictor.predict(point_coords=point, point_labels=np.array([1]))

plt.imshow(oct, cmap="gray")
plt.imshow(mask[0], cmap="jet", alpha=0.5)
plt.show()
