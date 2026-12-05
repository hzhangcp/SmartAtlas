"""PTL pulmonary-segment label conventions used by SmartAtlas-Surg.

PTL/Lung3D reference volumes use labels 1--10 for the ten right pulmonary
segments, 11--18 for the eight left segments, and reserve 19 for central/root
structures in the IPGN task. ``pygeo_dataset.py`` subtracts one from reference
voxel labels, so model classes 5--9 correspond to right S6--S10. Official graph
``data.y``/``y_edge`` values retain the original 1-based labels; these two
conventions must not be mixed.
"""

from __future__ import annotations

import numpy as np

RIGHT_SEGMENT_NAMES = {
    1: "S1", 2: "S2", 3: "S3", 4: "S4", 5: "S5",
    6: "S6", 7: "S7", 8: "S8", 9: "S9", 10: "S10",
}
LEFT_SEGMENT_NAMES = {
    11: "S1+2", 12: "S3", 13: "S4", 14: "S5",
    15: "S6", 16: "S7+8", 17: "S9", 18: "S10",
}
ORIGINAL_SEGMENT_NAMES = RIGHT_SEGMENT_NAMES | LEFT_SEGMENT_NAMES

ORIGINAL_RLL_LABELS = tuple(range(6, 11))
MODEL_RLL_CLASSES = tuple(label - 1 for label in ORIGINAL_RLL_LABELS)
ORIGINAL_RML_LABELS = (4, 5)
MODEL_RML_CLASSES = tuple(label - 1 for label in ORIGINAL_RML_LABELS)
MODEL_ROOT_CLASS = 18


def model_class_to_original(labels):
    """Convert zero-based IPGN predictions/targets to original PTL labels."""
    return np.asarray(labels) + 1


def original_to_model_class(labels):
    """Convert original PTL reference labels to zero-based IPGN classes."""
    return np.asarray(labels) - 1


def rll_mask(labels, convention: str):
    """Return a right-lower-lobe mask under an explicit label convention."""
    values = np.asarray(labels)
    if convention == "model":
        return (values >= MODEL_RLL_CLASSES[0]) & (values <= MODEL_RLL_CLASSES[-1])
    if convention == "original":
        return (values >= ORIGINAL_RLL_LABELS[0]) & (values <= ORIGINAL_RLL_LABELS[-1])
    raise ValueError(f"unknown PTL label convention: {convention}")


def model_segment_name(class_id: int) -> str:
    """Return an anatomical segment name, or the explicit central/root label."""
    if class_id == MODEL_ROOT_CLASS:
        return "中央/根干"
    return ORIGINAL_SEGMENT_NAMES.get(class_id + 1, f"未知类别{class_id}")
