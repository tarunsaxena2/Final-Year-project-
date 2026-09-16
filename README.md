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
├── lsb_stego.py            # Technique 1: pure LSB embed/extract
├── metrics.py               # MSE / PSNR (paper Section IV)
├── rsa_utils.py              # RSA keygen / encrypt / decrypt
├── naive_r_channel_stego.py  # Technique 2: paper's original R-channel method
├── rsa_lsb_stego.py          # Technique 3: RSA + LSB combined
├── main.py                   # Demo: runs all 3, prints MSE/PSNR comparison table
└── outputs/                  # Generated stego images (git-ignored)
```

## Usage
```bash
pip install pillow numpy sympy
python main.py
```

## Status
🚧 In progress — see roadmap for the day-by-day plan.
