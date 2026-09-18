"""
Image quality metrics used to evaluate steganography performance,
as defined in Section IV of the paper (MSE, PSNR, and Capacity).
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


def calculate_capacity(image, bits_per_pixel=3):
    """
    Capacity, as described in the paper (Section IV.C): the amount of
    data that can be hidden in an image without altering its integrity,
    expressed in bits-per-pixel (bpp) as well as total bits/bytes.

    For 1-bit LSB substitution across all three RGB channels (the
    technique used in this project's lsb_stego.py), each pixel can
    hold 3 bits -- one per channel -- so bits_per_pixel defaults to 3.
    Pass bits_per_pixel=1 to measure a single-channel scheme such as
    the R-Channel technique (Section III.B.1), which only uses the
    Red channel.
    """
    width, height = image.size
    num_pixels = width * height
    total_bits = num_pixels * bits_per_pixel
    total_bytes = total_bits // 8
    return {
        "bits_per_pixel": bits_per_pixel,
        "num_pixels": num_pixels,
        "total_bits": total_bits,
        "total_bytes": total_bytes,
    }
