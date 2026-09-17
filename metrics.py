"""
Image quality metrics used to evaluate steganography performance,
as defined in Section IV of the paper (MSE and PSNR).
"""
import numpy as np


def calculate_mse(img1, img2):
    """Mean Squared Error between two same-size RGB images."""
    arr1 = np.array(img1, dtype=np.float64)
    arr2 = np.array(img2, dtype=np.float64)
    return float(np.mean((arr1 - arr2) ** 2))


def calculate_psnr(mse, max_pixel=255.0):
    """Peak Signal-to-Noise Ratio in dB, given MSE."""
    if mse == 0:
        return float('inf')
    return float(10 * np.log10((max_pixel ** 2) / mse))
