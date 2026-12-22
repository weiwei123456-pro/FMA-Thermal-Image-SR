# ============================================================
# New: texture-sharpness metric (Laplacian variance)
# ============================================================
import cv2
import numpy as np
def compute_laplacian_variance(pred):
    """
    Laplacian variance of one or more thermal images, used as a sharpness measure.
    Larger values indicate sharper images with more detail.

    Args:
        pred: predicted image [B, 1, H, W], torch.Tensor

    Returns:
        lap_var: mean Laplacian variance, float
    """
    # Move the tensor from GPU to CPU and convert to a numpy array
    # Ensure values lie in [0, 255], since OpenCV expects uint8 or float32/64 in the 0-255 range
    pred_np = pred.detach().cpu().numpy()
    pred_np = np.clip(pred_np * 255.0, 0, 255).astype(np.uint8)  # assumes [0,1] input

    lap_vars = []
    for i in range(pred_np.shape[0]):  # iterate over the batch
        img = pred_np[i, 0]  # take the single-channel image (H, W)
        # Compute the Laplacian variance
        lap_var = cv2.Laplacian(img, cv2.CV_64F).var()
        lap_vars.append(lap_var)

    return float(np.mean(lap_vars))