"""
Improved combined technique: real secure RSA (large modulus) + LSB
embedding of the ciphertext bytes. This fixes the small-keyspace
weakness of the paper's naive R-channel method (r_channel_stego.py)
while keeping the same "encrypt, then hide" idea from Section III.B.

Each RSA-encrypted character is serialized as a fixed-width hex string
(width depends on key size) and the resulting hex string is embedded
into the image using the same LSB routine as lsb_stego.py.
"""
from rsa_utils import encrypt_text, decrypt_text
from lsb_stego import embed_lsb, extract_lsb


def _hex_width(n):
    return ((n.bit_length() + 7) // 8) * 2


def rsa_lsb_embed(image_path, secret_text, output_path, pub):
    """Encrypt secret_text with RSA, then LSB-embed the ciphertext."""
    hex_width = _hex_width(pub[1])
    cipher_ints = encrypt_text(secret_text, pub)
    hex_str = ''.join(format(c, f'0{hex_width}x') for c in cipher_ints)
    embed_lsb(image_path, hex_str, output_path)
    return hex_width


def rsa_lsb_extract(image_path, priv):
    """Extract the hidden hex ciphertext via LSB, then RSA-decrypt it."""
    hex_width = _hex_width(priv[1])
    hex_str = extract_lsb(image_path)
    if len(hex_str) % hex_width != 0:
        raise ValueError(
            "Extracted data is not a whole number of ciphertext blocks -- "
            "wrong private key, wrong image, or corrupted stego image."
        )
    n_chunks = len(hex_str) // hex_width
    cipher_ints = [
        int(hex_str[i * hex_width:(i + 1) * hex_width], 16)
        for i in range(n_chunks)
    ]
    return decrypt_text(cipher_ints, priv)
