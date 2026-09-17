"""
R-Color Channel + RSA steganography — Section III.B.1 of the paper
(the paper's original proposed method).

Instead of touching only the LSB, this technique replaces the entire
Red-channel value of each pixel with the RSA-encrypted value of one
secret-message character. Because a pixel's Red channel only holds
0-255, this requires an RSA modulus n < 256 — this is a real
limitation of the paper's own method (small keyspace = weak security),
so it is kept here strictly for fidelity/comparison with the paper,
not as the secure technique (see rsa_lsb_stego.py for that).

Layout used (matches the paper's description):
  pixel (0,0)  -> R channel stores the message length (<= 255 chars)
  pixel (i+1)  -> R channel stores encrypt(ord(message[i]))
"""
import random

import numpy as np
from PIL import Image
from sympy import isprime

from rsa_utils import encrypt_int, decrypt_int

# Minimum n so every printable-ASCII character (codes 0-127) fits in the
# Red channel after encryption. Below this, common text would randomly
# fail depending on which small key got picked.
_MIN_N_FOR_ASCII = 128


def generate_small_keypair(max_n=256):
    """
    Pick a *random* small (p, q) pair with n = p*q in [_MIN_N_FOR_ASCII, max_n),
    and a random valid public exponent e.

    Previously this deterministically picked the single (p, q) pair that
    maximized n -- every run produced the exact same key, which is a poor
    stand-in for "generate a key pair" even for a deliberately weak,
    paper-faithful demo. Randomizing the choice keeps the same n < 256
    constraint (Red channel = 1 byte) while actually varying per run.
    """
    primes = [p for p in range(2, 40) if isprime(p)]
    candidates = [
        (p * q, p, q)
        for p in primes for q in primes
        if p != q and _MIN_N_FOR_ASCII <= p * q < max_n
    ]
    if not candidates:
        raise ValueError("Could not find a suitable small prime pair.")

    n, p, q = random.choice(candidates)
    phi = (p - 1) * (q - 1)

    e_candidates = [c for c in range(3, phi) if isprime(c) and phi % c != 0]
    if not e_candidates:
        raise ValueError("Could not find a valid public exponent e.")
    e = random.choice(e_candidates)

    d = pow(e, -1, phi)
    return (e, n), (d, n)


def embed_r_channel(image_path, secret_text, output_path, pub):
    from lsb_stego import _check_lossless_target
    _check_lossless_target(output_path)

    e, n = pub
    if len(secret_text) > 255:
        raise ValueError("Message must be <= 255 characters (paper's own limit).")
    for ch in secret_text:
        if ord(ch) >= n:
            raise ValueError(
                f"Character '{ch}' (code {ord(ch)}) is too large for key "
                f"modulus n={n}. This is the small-key limitation of this "
                f"technique — use rsa_lsb_stego.py for arbitrary text."
            )

    img = Image.open(image_path).convert('RGB')
    arr = np.array(img)  # (H, W, 3) uint8
    flat = arr.reshape(-1, 3)  # view: (num_pixels, 3)
    if flat.shape[0] < len(secret_text) + 1:
        raise ValueError("Image too small to hold this message.")

    # Only touch the Red channel of the pixels actually used — no need
    # to materialize or copy every pixel in the image like getdata() did.
    flat[0, 0] = len(secret_text)
    cipher_vals = [encrypt_int(ord(ch), pub) for ch in secret_text]
    flat[1:len(secret_text) + 1, 0] = cipher_vals

    stego_img = Image.fromarray(arr, 'RGB')
    stego_img.save(output_path)
    return stego_img


def extract_r_channel(image_path, priv):
    img = Image.open(image_path).convert('RGB')
    arr = np.array(img)
    flat = arr.reshape(-1, 3)

    length = int(flat[0, 0])
    if length + 1 > flat.shape[0]:
        raise ValueError(
            "Corrupted stego image or wrong image: declared message length "
            "exceeds the number of pixels available."
        )
    cipher_vals = flat[1:length + 1, 0]
    return ''.join(chr(decrypt_int(int(c), priv)) for c in cipher_vals)
