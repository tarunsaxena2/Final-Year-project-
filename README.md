# Data Hiding using Image Steganography — Implementation

Python implementation of the techniques from the paper
**"Data Hiding using Image Steganography"** (Srivastava, Dixit, Srivastava — ISCON 2023):

1. **LSB Steganography** — hides text in the least significant bit of each RGB channel.
2. **Naive R-Channel + RSA** — the paper's original method: encrypts each character with a
   small-modulus RSA key and stores the cipher value directly in the Red channel.
3. **RSA (secure) + LSB** — an improved/combined mode: real RSA encryption (large keys),
   then the ciphertext bytes are embedded using LSB substitution (more secure than mode 2).

## Project structure
```
steganography_project/
├── lsb_stego.py          # Technique 1: pure LSB embed/extract (UTF-8, length-prefixed)
├── metrics.py             # MSE / PSNR (paper Section IV)
├── rsa_utils.py            # RSA keygen / encrypt / decrypt (paper's 9-step algorithm)
├── r_channel_stego.py      # Technique 2: paper's original R-channel method (Sec III.B.1)
├── rsa_lsb_stego.py        # Technique 3: RSA + LSB combined (improved)
├── main.py                 # Demo: runs all 3, prints MSE/PSNR comparison table
└── outputs/                # Generated stego images (git-ignored)
```

## Usage
```bash
pip install pillow numpy sympy
python main.py
```

## Notes / known limitations
- The R-Channel technique (`r_channel_stego.py`) uses a deliberately small RSA modulus
  (n < 256) so a cipher value fits in one Red-channel byte, per the paper's own design.
  This is a small keyspace and is kept only for fidelity/comparison with the paper —
  use `rsa_lsb_stego.py` for actual secure hiding.
- RSA here is textbook/vanilla (no OAEP padding), matching the paper's own approach.
  This means identical plaintext characters always encrypt to the same ciphertext value.
- Output images must be saved in a lossless format (.png, .bmp, .tiff) — LSB/R-channel
  data does not survive lossy formats like .jpg. This is enforced with a clear error.
- Supports full Unicode text (Hindi/Devanagari, emoji, etc.) via UTF-8 encoding.

## Status
✅ Core implementation complete (LSB, R-Channel+RSA, secure RSA+LSB) and reviewed for
robustness (Unicode support, lossless-format guard, bounds checks, randomized keys).
