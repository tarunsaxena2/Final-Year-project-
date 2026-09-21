"""
Image quality and statistical metrics used to evaluate steganography and encryption
performance (MSE, PSNR, SSIM, MAE, Information Entropy, Adjacent Correlation,
NPCR, UACI, Chi-Square, and Capacity).
"""
import numpy as np
from skimage.metrics import structural_similarity as ssim


def calculate_mse(img1, img2):
    """Mean Squared Error between two same-size images."""
    arr1 = np.array(img1, dtype=np.float64)
    arr2 = np.array(img2, dtype=np.float64)
    return float(np.mean((arr1 - arr2) ** 2))


def calculate_psnr(mse, max_pixel=255.0):
    """Peak Signal-to-Noise Ratio in dB, given MSE."""
    if mse == 0:
        return float('inf')
    return float(10 * np.log10((max_pixel ** 2) / mse))


def calculate_ssim(img1, img2):
    """Structural Similarity Index (SSIM) between 0.0 and 1.0."""
    arr1 = np.array(img1)
    arr2 = np.array(img2)
    if arr1.ndim == 3:
        return float(ssim(arr1, arr2, channel_axis=2, data_range=255))
    return float(ssim(arr1, arr2, data_range=255))


def calculate_mae(img1, img2):
    """Mean Absolute Error (average absolute pixel delta)."""
    arr1 = np.array(img1, dtype=np.float64)
    arr2 = np.array(img2, dtype=np.float64)
    return float(np.mean(np.abs(arr1 - arr2)))


def calculate_entropy(image):
    """Shannon Information Entropy in bits/pixel."""
    arr = np.array(image)
    gray = arr if arr.ndim == 2 else np.mean(arr, axis=2).astype(np.uint8)
    hist, _ = np.histogram(gray, bins=256, range=(0, 256), density=True)
    hist = hist[hist > 0]
    return float(-np.sum(hist * np.log2(hist)))


def calculate_correlation(image):
    """Horizontal Adjacent Pixel Correlation Coefficient (r_xy)."""
    arr = np.array(image)
    gray = arr if arr.ndim == 2 else np.mean(arr, axis=2).astype(np.float64)
    x = gray[:, :-1].flatten()
    y = gray[:, 1:].flatten()
    std_x, std_y = np.std(x), np.std(y)
    if std_x == 0 or std_y == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def calculate_npcr(img1, img2):
    """Number of Pixels Change Rate (NPCR) in percentage."""
    arr1 = np.array(img1)
    arr2 = np.array(img2)
    diff = np.any(arr1 != arr2, axis=-1) if arr1.ndim == 3 else (arr1 != arr2)
    return float(np.sum(diff) / (arr1.shape[0] * arr1.shape[1]) * 100.0)


def calculate_uaci(img1, img2):
    """Unified Average Changing Intensity (UACI) in percentage."""
    arr1 = np.array(img1, dtype=np.float64)
    arr2 = np.array(img2, dtype=np.float64)
    diff = np.abs(arr1 - arr2)
    return float(np.mean(diff) / 255.0 * 100.0)


def calculate_chi_square(image):
    """Chi-Square statistic of histogram against uniform distribution."""
    arr = np.array(image)
    gray = arr if arr.ndim == 2 else np.mean(arr, axis=2).astype(np.uint8)
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    expected = len(gray.flatten()) / 256.0
    return float(np.sum(((hist - expected) ** 2) / expected))


def calculate_capacity(image, bits_per_pixel=3):
    """
    Capacity, as described in the paper (Section IV.C): the amount of
    data that can be hidden in an image without altering its integrity,
    expressed in bits-per-pixel (bpp) as well as total bits/bytes.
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


def get_full_metrics_comparison(cover_img, stego_img):
    """
    Computes comparative parameters between original and encoded/encrypted images.
    Returns structured records suitable for tabular visual comparison.
    """
    mse_val = calculate_mse(cover_img, stego_img)
    psnr_val = calculate_psnr(mse_val)
    ssim_val = calculate_ssim(cover_img, stego_img)
    mae_val = calculate_mae(cover_img, stego_img)
    npcr_val = calculate_npcr(cover_img, stego_img)
    uaci_val = calculate_uaci(cover_img, stego_img)

    ent_cover = calculate_entropy(cover_img)
    ent_stego = calculate_entropy(stego_img)

    corr_cover = calculate_correlation(cover_img)
    corr_stego = calculate_correlation(stego_img)

    chi_cover = calculate_chi_square(cover_img)
    chi_stego = calculate_chi_square(stego_img)

    return [
        {
            "Parameter": "Peak Signal-to-Noise Ratio (PSNR)",
            "Original (Cover)": "Infinity (dB)",
            "Processed (Stego/Enc)": f"{psnr_val:.2f} dB" if psnr_val != float('inf') else "Infinity",
            "Ideal / Baseline": "> 40.0 dB",
            "Status": "High Fidelity" if psnr_val > 40 else "Distorted / Encrypted",
        },
        {
            "Parameter": "Mean Squared Error (MSE)",
            "Original (Cover)": "0.00",
            "Processed (Stego/Enc)": f"{mse_val:.4f}",
            "Ideal / Baseline": "< 5.0",
            "Status": "Imperceptible" if mse_val < 5.0 else "High Difference",
        },
        {
            "Parameter": "Structural Similarity (SSIM)",
            "Original (Cover)": "1.0000",
            "Processed (Stego/Enc)": f"{ssim_val:.4f}",
            "Ideal / Baseline": ">= 0.98",
            "Status": "Structure Intact" if ssim_val >= 0.98 else "Scrambled",
        },
        {
            "Parameter": "Mean Absolute Error (MAE)",
            "Original (Cover)": "0.00",
            "Processed (Stego/Enc)": f"{mae_val:.4f}",
            "Ideal / Baseline": "< 1.0",
            "Status": "Minimal Alteration" if mae_val < 1.0 else "High Deviation",
        },
        {
            "Parameter": "Information Entropy",
            "Original (Cover)": f"{ent_cover:.4f} bpp",
            "Processed (Stego/Enc)": f"{ent_stego:.4f} bpp",
            "Ideal / Baseline": "~ Original Cover",
            "Status": "Consistent" if abs(ent_cover - ent_stego) < 0.2 else "Randomized",
        },
        {
            "Parameter": "Adjacent Correlation (r_xy)",
            "Original (Cover)": f"{corr_cover:.4f}",
            "Processed (Stego/Enc)": f"{corr_stego:.4f}",
            "Ideal / Baseline": "> 0.90",
            "Status": "Natural Correlation" if corr_stego > 0.90 else "De-correlated",
        },
        {
            "Parameter": "Number of Pixels Change Rate (NPCR)",
            "Original (Cover)": "0.00%",
            "Processed (Stego/Enc)": f"{npcr_val:.2f}%",
            "Ideal / Baseline": "< 5.0% (Stego)",
            "Status": "Subtle Replacement" if npcr_val < 5.0 else "High Dispersion",
        },
        {
            "Parameter": "Unified Average Changing Intensity (UACI)",
            "Original (Cover)": "0.00%",
            "Processed (Stego/Enc)": f"{uaci_val:.2f}%",
            "Ideal / Baseline": "< 1.0% (Stego)",
            "Status": "Low Intensity Shift" if uaci_val < 1.0 else "Significant Shift",
        },
        {
            "Parameter": "Histogram Chi-Square (χ²)",
            "Original (Cover)": f"{chi_cover:.1f}",
            "Processed (Stego/Enc)": f"{chi_stego:.1f}",
            "Ideal / Baseline": "~ Original Cover",
            "Status": "Preserved Distribution" if abs(chi_cover - chi_stego) < 500 else "Altered Distribution",
        },
    ]
