"""
Reproduces the paper's Section V pixel-value scatter plots (Fig. 5, 6, 8, 9):
"Effect of LSB Technique on Image" and "Effect of RSA Technique on Image" --
original pixel/channel values plotted against their encoded counterparts.

These are diagnostic plots, not a correctness check: LSB substitution only
ever moves a pixel value by at most 1 (changing only the least significant
bit), so points hug the y=x diagonal almost exactly. The R-Channel + RSA
technique replaces the entire Red-channel byte with a cipher value, so its
points scatter far more widely -- visually showing why that technique
introduces more distortion than plain LSB, matching the paper's own
MSE/PSNR results.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")  # no display needed; just save PNG files
import matplotlib.pyplot as plt


def plot_lsb_effect(original_img, stego_img, save_path, n_samples=40, seed=0):
    """
    Fig. 5 / Fig. 6 style plot: original pixel value vs. LSB-encoded
    pixel value, sampled from the pixels the message actually touched.

    Sampling is restricted to positions where original and stego values
    differ (i.e. where a message bit was actually embedded) rather than
    randomly across the whole image -- for a short message in a large
    image, a purely random sample would mostly land on untouched pixels
    and trivially show a perfect diagonal regardless of the technique.
    """
    orig = np.array(original_img.convert("RGB"))
    stego = np.array(stego_img.convert("RGB"))

    flat_orig = orig.reshape(-1)
    flat_stego = stego.reshape(-1)
    changed = np.flatnonzero(flat_orig != flat_stego)
    pool = changed if changed.size > 0 else np.arange(flat_orig.size)

    rng = np.random.default_rng(seed)
    idx = rng.choice(pool, size=min(n_samples, pool.size), replace=False)
    idx.sort()

    x = flat_orig[idx]
    y = flat_stego[idx]

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(x, y, color="#2f62d6")
    ax.set_xlabel("Original Image Pixel LSB Value")
    ax.set_ylabel("Encoded Image Pixel LSB Value")
    ax.set_title("Effect of LSB Technique on Image")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    return save_path


def plot_channel_effect(original_img, stego_img, save_path, channel="R", n_samples=40, seed=0):
    """
    Fig. 8 / Fig. 9 style plot: original Red-channel value vs. encoded
    Red-channel value, for the R-Channel + RSA technique. Points scatter
    away from the diagonal because the whole byte is replaced with a
    cipher value rather than just its least significant bit.

    Like plot_lsb_effect, sampling is restricted to channel values that
    actually changed, so a short message doesn't get diluted by the
    untouched majority of a large image.
    """
    ch_idx = {"R": 0, "G": 1, "B": 2}[channel]
    orig = np.array(original_img.convert("RGB"))[:, :, ch_idx].reshape(-1)
    stego = np.array(stego_img.convert("RGB"))[:, :, ch_idx].reshape(-1)

    changed = np.flatnonzero(orig != stego)
    pool = changed if changed.size > 0 else np.arange(orig.size)

    rng = np.random.default_rng(seed)
    idx = rng.choice(pool, size=min(n_samples, pool.size), replace=False)
    idx.sort()

    x = orig[idx]
    y = stego[idx]

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(x, y, color="#2f62d6")
    ax.set_xlabel(f"Original Image Pixel {channel} Channel Value")
    ax.set_ylabel(f"Encoded Image Pixel {channel} Channel Value")
    ax.set_title("Effect of RSA Technique on Image")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    return save_path
