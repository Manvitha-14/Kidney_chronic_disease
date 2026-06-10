import nibabel as nib
import numpy as np
import cv2

def load_nifti_slice(path):
    img = nib.load(path)
    data = img.get_fdata()

    # Take middle slice
    slice_index = data.shape[2] // 2
    slice_img = data[:, :, slice_index]

    # Normalize
    slice_img = slice_img - np.min(slice_img)
    slice_img = slice_img / np.max(slice_img)
    slice_img = (slice_img * 255).astype(np.uint8)

    # Resize
    slice_img = cv2.resize(slice_img, (224, 224))

    return slice_img