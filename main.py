"""
Demo / evaluation script -- reproduces the paper's Section IV & V
workflow across TWO test images (mirroring the paper's own use of
Lenna and Pepper in Table I/II) with complete 8-10 parameter comparison
(PSNR, MSE, SSIM, MAE, Entropy, Correlation, NPCR, UACI, and Chi-Square).
"""
import os
from PIL import Image
import numpy as np

from lsb_stego import embed_lsb, extract_lsb
from r_channel_stego import generate_small_keypair, embed_r_channel, extract_r_channel
from rsa_lsb_stego import rsa_lsb_embed, rsa_lsb_extract
from rsa_utils import generate_keypair
from metrics import (
    calculate_mse,
    calculate_psnr,
    calculate_capacity,
    get_full_metrics_comparison
)
from pixel_analysis import plot_lsb_effect, plot_channel_effect


def create_test_image_gradient(path, size=(256, 256)):
    """First synthetic test image (stands in for the paper's Lenna) --
    a smooth diagonal gradient. Fully vectorized, no per-pixel loop."""
    w, h = size
    x = np.arange(w, dtype=np.uint16)
    y = np.arange(h, dtype=np.uint16)
    r = np.tile(x % 256, (h, 1)).astype(np.uint8)
    g = np.tile((y % 256).reshape(-1, 1), (1, w)).astype(np.uint8)
    b = ((x[np.newaxis, :] + y[:, np.newaxis]) % 256).astype(np.uint8)
    arr = np.stack([r, g, b], axis=-1)
    Image.fromarray(arr, 'RGB').save(path)


def create_test_image_rings(path, size=(256, 256)):
    """Second synthetic test image (stands in for the paper's Pepper) --
    a busier concentric-ring/wave pattern, visually distinct from the
    gradient image so both techniques get tested on different pixel
    statistics. Fully vectorized, no per-pixel loop."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cx, cy = w / 2, h / 2
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    r = (np.sin(dist / 6.0) * 127 + 128).astype(np.uint8)
    g = (np.cos(dist / 9.0) * 127 + 128).astype(np.uint8)
    b = (np.sin(dist / 13.0 + 1.0) * 127 + 128).astype(np.uint8)
    arr = np.stack([r, g, b], axis=-1)
    Image.fromarray(arr, 'RGB').save(path)


def print_comparison_table(method_name, original_img, stego_img):
    """Prints the full 8-10 parameter comparison before and after embedding/encryption."""
    metrics = get_full_metrics_comparison(original_img, stego_img)
    print(f"\n--- {method_name} Parameter Comparison (Before vs After) ---")
    print(f"{'Parameter':<38} | {'Original (Cover)':<18} | {'Processed (Stego/Enc)':<22} | {'Status'}")
    print("-" * 95)
    for row in metrics:
        print(f"{row['Parameter']:<38} | {row['Original (Cover)']:<18} | {row['Processed (Stego/Enc)']:<22} | {row['Status']}")
    print("-" * 95)


def run_lsb(name, path, original_img, secret_message, save_plot=False):
    out = f'outputs/{name}_stego_lsb.png'
    embed_lsb(path, secret_message, out)
    extracted = extract_lsb(out)
    stego_img = Image.open(out).convert('RGB')
    mse = calculate_mse(original_img, stego_img)
    psnr = calculate_psnr(mse)
    print(f"  [{name}] LSB      Match: {extracted == secret_message}   "
          f"MSE: {mse:.6f}   PSNR: {psnr:.4f} dB")

    print_comparison_table(f"[{name}] LSB Technique", original_img, stego_img)

    if save_plot:
        plot_lsb_effect(original_img, stego_img, 'outputs/effect_lsb.png')
    return mse, psnr


def run_r_channel(name, path, original_img, small_message, save_plot=False):
    out = f'outputs/{name}_stego_r_channel.png'
    pub, priv = generate_small_keypair()
    embed_r_channel(path, small_message, out, pub)
    extracted = extract_r_channel(out, priv)
    stego_img = Image.open(out).convert('RGB')
    mse = calculate_mse(original_img, stego_img)
    psnr = calculate_psnr(mse)
    print(f"  [{name}] R-Channel Match: {extracted == small_message}   "
          f"MSE: {mse:.6f}   PSNR: {psnr:.4f} dB   (key n={pub[1]})")

    print_comparison_table(f"[{name}] R-Channel + RSA", original_img, stego_img)

    if save_plot:
        plot_channel_effect(original_img, stego_img, 'outputs/effect_rsa.png')
    return mse, psnr


def run_rsa_lsb(name, path, original_img, secret_message):
    out = f'outputs/{name}_stego_rsa_lsb.png'
    pub, priv = generate_keypair(bits=128)
    rsa_lsb_embed(path, secret_message, out, pub)
    extracted = rsa_lsb_extract(out, priv)
    stego_img = Image.open(out).convert('RGB')
    mse = calculate_mse(original_img, stego_img)
    psnr = calculate_psnr(mse)
    print(f"  [{name}] RSA+LSB  Match: {extracted == secret_message}   "
          f"MSE: {mse:.6f}   PSNR: {psnr:.4f} dB")

    print_comparison_table(f"[{name}] RSA + LSB Technique", original_img, stego_img)
    return mse, psnr


def print_table(title, rows):
    """rows: list of (image_name, mse, psnr) -- paper Table I/II format."""
    print("=" * 70)
    print(title)
    print("=" * 70)
    print(f"{'S.No.':<7}{'Images':<14}{'MSE':<15}{'PSNR':<12}")
    for i, (image_name, mse, psnr) in enumerate(rows, start=1):
        print(f"{i:<7}{image_name:<14}{mse:<15.6f}{psnr:<12.4f}")
    print()


def main():
    os.makedirs('outputs', exist_ok=True)

    images = [("Gradient", 'outputs/gradient.png'), ("Rings", 'outputs/rings.png')]
    create_test_image_gradient(images[0][1])
    create_test_image_rings(images[1][1])

    secret_message = "Steganography secures secret data inside images."
    small_message = "Hi Tarun"

    lsb_rows, r_channel_rows, rsa_lsb_rows = [], [], []

    for i, (name, path) in enumerate(images):
        original_img = Image.open(path).convert('RGB')

        print("=" * 70)
        print(f"IMAGE: {name} ({original_img.size[0]}x{original_img.size[1]})")
        print("=" * 70)

        cap = calculate_capacity(original_img)
        print(f"Capacity (Sec. IV.C): {cap['bits_per_pixel']} bpp -> "
              f"{cap['total_bytes']} bytes total")

        save_plot = (i == 0)  # save the Fig. 5/6/8/9-style plots once, for the first image
        mse_lsb, psnr_lsb = run_lsb(name, path, original_img, secret_message, save_plot)
        mse_r, psnr_r = run_r_channel(name, path, original_img, small_message, save_plot)
        mse_rl, psnr_rl = run_rsa_lsb(name, path, original_img, secret_message)
        print()

        lsb_rows.append((name, mse_lsb, psnr_lsb))
        r_channel_rows.append((name, mse_r, psnr_r))
        rsa_lsb_rows.append((name, mse_rl, psnr_rl))

    # ---------------- Summary tables (paper Table I & II format) ----------------
    print_table("TABLE I -- PERFORMANCE ANALYSIS ON LSB TECHNIQUE", lsb_rows)
    print_table("TABLE I(b) -- R-CHANNEL + SMALL RSA (paper's original method)", r_channel_rows)
    print_table("TABLE II -- PERFORMANCE ANALYSIS ON RSA (SECURE) + LSB TECHNIQUE", rsa_lsb_rows)

    print("Saved pixel-value scatter plots (paper Fig. 5/6/8/9 style, from the "
          f"'{images[0][0]}' image) to:")
    print("  outputs/effect_lsb.png  -- Effect of LSB Technique on Image")
    print("  outputs/effect_rsa.png  -- Effect of RSA Technique on Image")


if __name__ == '__main__':
    main()
