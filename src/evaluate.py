"""Evaluation metrics for segmentation models."""

import numpy as np
from sklearn.metrics import confusion_matrix, classification_report


def compute_iou(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict:
    """Compute per-class and mean IoU."""
    cm = confusion_matrix(y_true.flatten(), y_pred.flatten(), labels=range(num_classes))
    iou_per_class = {}

    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        iou = tp / (tp + fp + fn + 1e-8)
        iou_per_class[c] = iou

    mean_iou = np.mean(list(iou_per_class.values()))
    return {"per_class_iou": iou_per_class, "mean_iou": mean_iou}


def evaluation_report(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str] | None = None) -> str:
    """Generate a full classification report."""
    return classification_report(y_true.flatten(), y_pred.flatten(), target_names=class_names, zero_division=0)
