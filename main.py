"""
Demo / evaluation script — reproduces the paper's Section IV & V
workflow: embed a secret message with each technique, extract it back,
and report MSE / PSNR exactly like Table I and Table II of the paper.
"""
import os
from PIL import Image
import numpy as np

from lsb_stego import embed_lsb, extract_lsb
from r_channel_stego import generate_small_keypair, embed_r_channel, extract_r_channel
from rsa_lsb_stego import rsa_lsb_embed, rsa_lsb_extract
from rsa_utils import generate_keypair
from metrics import calculate_mse, calculate_psnr, calculate_capacity
from pixel_analysis import plot_lsb_effect, plot_channel_effect


def create_test_image(path, size=(256, 256)):
    """Generate a synthetic RGB test image (no external/copyrighted images needed).
    Fully vectorized with NumPy broadcasting -- no per-pixel Python loop."""
    w, h = size
    x = np.arange(w, dtype=np.uint16)
    y = np.arange(h, dtype=np.uint16)
    r = np.tile(x % 256, (h, 1)).astype(np.uint8)
    g = np.tile((y % 256).reshape(-1, 1), (1, w)).astype(np.uint8)
    b = ((x[np.newaxis, :] + y[:, np.newaxis]) % 256).astype(np.uint8)
    arr = np.stack([r, g, b], axis=-1)
    img = Image.fromarray(arr, 'RGB')
    img.save(path)
    return img


def main():
    os.makedirs('outputs', exist_ok=True)
    original_path = 'outputs/original.png'
    create_test_image(original_path)
    original_img = Image.open(original_path).convert('RGB')

    secret_message = "Steganography secures secret data inside images."
    results = []

    # ---------------- Capacity (Section IV.C) ----------------
    cap = calculate_capacity(original_img)
    print("=" * 70)
    print("CAPACITY (Section IV.C)")
    print("=" * 70)
    print(f"Image size: {original_img.size[0]}x{original_img.size[1]} "
          f"({cap['num_pixels']} pixels)")
    print(f"Capacity: {cap['bits_per_pixel']} bits per pixel -> "
          f"{cap['total_bits']} bits ({cap['total_bytes']} bytes) total\n")

    # ---------------- Technique 1: LSB ----------------
    print("=" * 70)
    print("TECHNIQUE 1: LSB STEGANOGRAPHY (Section III.A)")
    print("=" * 70)
    lsb_output = 'outputs/stego_lsb.png'
    embed_lsb(original_path, secret_message, lsb_output)
    extracted = extract_lsb(lsb_output)
    print(f"Original : {secret_message}")
    print(f"Extracted: {extracted}")
    print(f"Match: {extracted == secret_message}")

    stego_lsb_img = Image.open(lsb_output).convert('RGB')
    mse_lsb = calculate_mse(original_img, stego_lsb_img)
    psnr_lsb = calculate_psnr(mse_lsb)
    print(f"MSE: {mse_lsb:.6f}   PSNR: {psnr_lsb:.4f} dB\n")
    results.append(("LSB", mse_lsb, psnr_lsb))
    plot_lsb_effect(original_img, stego_lsb_img, 'outputs/effect_lsb.png')

    # ---------------- Technique 2: Naive R-Channel + RSA (paper's method) ----------------
    print("=" * 70)
    print("TECHNIQUE 2: R-CHANNEL + RSA -- paper's original method (Section III.B.1)")
    print("=" * 70)
    small_message = "Hi Tarun"
    pub_small, priv_small = generate_small_keypair()
    print(f"Small RSA keys -> public: {pub_small}  private: {priv_small}")
    r_output = 'outputs/stego_r_channel.png'
    embed_r_channel(original_path, small_message, r_output, pub_small)
    extracted_r = extract_r_channel(r_output, priv_small)
    print(f"Original : {small_message}")
    print(f"Extracted: {extracted_r}")
    print(f"Match: {extracted_r == small_message}")

    stego_r_img = Image.open(r_output).convert('RGB')
    mse_r = calculate_mse(original_img, stego_r_img)
    psnr_r = calculate_psnr(mse_r)
    print(f"MSE: {mse_r:.6f}   PSNR: {psnr_r:.4f} dB")
    print("NOTE: n < 256 here is a real weakness of this method -- tiny keyspace.\n")
    results.append(("R-Channel + small RSA (paper)", mse_r, psnr_r))
    plot_channel_effect(original_img, stego_r_img, 'outputs/effect_rsa.png')

    # ---------------- Technique 3: Secure RSA + LSB (improved) ----------------
    print("=" * 70)
    print("TECHNIQUE 3: SECURE RSA + LSB -- improved combined technique")
    print("=" * 70)
    pub, priv = generate_keypair(bits=128)
    rsa_lsb_output = 'outputs/stego_rsa_lsb.png'
    rsa_lsb_embed(original_path, secret_message, rsa_lsb_output, pub)
    extracted_rsa_lsb = rsa_lsb_extract(rsa_lsb_output, priv)
    print(f"Original : {secret_message}")
    print(f"Extracted: {extracted_rsa_lsb}")
    print(f"Match: {extracted_rsa_lsb == secret_message}")

    stego_rsa_lsb_img = Image.open(rsa_lsb_output).convert('RGB')
    mse_rsa_lsb = calculate_mse(original_img, stego_rsa_lsb_img)
    psnr_rsa_lsb = calculate_psnr(mse_rsa_lsb)
    print(f"MSE: {mse_rsa_lsb:.6f}   PSNR: {psnr_rsa_lsb:.4f} dB\n")
    results.append(("Secure RSA + LSB (improved)", mse_rsa_lsb, psnr_rsa_lsb))

    # ---------------- Summary table (like paper Table I & II) ----------------
    print("=" * 70)
    print("SUMMARY -- Performance Analysis (compare with paper's Table I/II)")
    print("=" * 70)
    print(f"{'Technique':<32}{'MSE':<15}{'PSNR (dB)':<12}")
    for name, mse, psnr in results:
        print(f"{name:<32}{mse:<15.6f}{psnr:<12.4f}")

    print("\nSaved pixel-value scatter plots (paper Fig. 5/6/8/9 style) to:")
    print("  outputs/effect_lsb.png  -- Effect of LSB Technique on Image")
    print("  outputs/effect_rsa.png  -- Effect of RSA Technique on Image")


if __name__ == '__main__':
    main()
