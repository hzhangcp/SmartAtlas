"""Exploratory image-structure metrics for generated surgical illustrations.

These measurements describe dark-line structure inside a prespecified display
ROI. They are not branch-level anatomical accuracy or registration proof.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.morphology import remove_small_objects, skeletonize


def ink_mask(gray, threshold=130, min_component=30):
    """Threshold and denoise a hand-drawn panel without reconnecting branches."""
    mask = np.asarray(gray) < threshold
    mask = remove_small_objects(mask, min_size=min_component, connectivity=2)
    return mask


def mask_metrics(mask):
    """Return descriptive skeleton metrics for a binary display mask."""
    mask = np.asarray(mask, dtype=bool)
    labels, n_components = ndimage.label(mask, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())[1:]
    skeleton = skeletonize(mask)
    neighbors = ndimage.convolve(skeleton.astype(int), np.ones((3, 3)), mode="constant") - skeleton
    return {
        "mask_pixels": int(mask.sum()),
        "components": int(n_components),
        "largest_component_fraction": float(sizes.max() / mask.sum()) if mask.any() else 0.0,
        "skeleton_pixels": int(skeleton.sum()),
        "skeleton_endpoints": int(np.sum(skeleton & (neighbors == 1))),
        "skeleton_branch_pixels": int(np.sum(skeleton & (neighbors >= 3))),
    }
