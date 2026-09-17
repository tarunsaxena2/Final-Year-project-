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
from PIL import Image
from sympy import isprime

from rsa_utils import encrypt_int, decrypt_int


def generate_small_keypair(max_n=256):
    """
    Find small primes p, q such that n = p*q < max_n, maximizing n so
    the widest possible character set fits in a single Red-channel byte.
    """
    primes = [p for p in range(2, 40) if isprime(p)]
    best = None
    for p in primes:
        for q in primes:
            if p != q:
                n = p * q
                if n < max_n and (best is None or n > best[0]):
                    best = (n, p, q)
    if best is None:
        raise ValueError("Could not find suitable small prime pair.")

    n, p, q = best
    phi = (p - 1) * (q - 1)

    e = None
    for cand in range(3, phi):
        if isprime(cand) and phi % cand != 0:
            e = cand
            break
    if e is None:
        raise ValueError("Could not find a valid public exponent e.")

    d = pow(e, -1, phi)
    return (e, n), (d, n)


def embed_r_channel(image_path, secret_text, output_path, pub):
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
    pixels = list(img.getdata())
    if len(pixels) < len(secret_text) + 1:
        raise ValueError("Image too small to hold this message.")

    new_pixels = list(pixels)
    _, g0, b0 = new_pixels[0]
    new_pixels[0] = (len(secret_text), g0, b0)

    for i, ch in enumerate(secret_text):
        cipher_val = encrypt_int(ord(ch), pub)
        _, g, b = new_pixels[i + 1]
        new_pixels[i + 1] = (cipher_val, g, b)

    stego_img = Image.new('RGB', img.size)
    stego_img.putdata(new_pixels)
    stego_img.save(output_path)
    return stego_img


def extract_r_channel(image_path, priv):
    img = Image.open(image_path).convert('RGB')
    pixels = list(img.getdata())
    length = pixels[0][0]
    chars = []
    for i in range(length):
        cipher_val = pixels[i + 1][0]
        m = decrypt_int(cipher_val, priv)
        chars.append(chr(m))
    return ''.join(chars)
