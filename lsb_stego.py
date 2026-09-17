"""
Least Significant Bit (LSB) steganography — Section III.A of the paper.

Embeds a secret text message into the LSB of each RGB channel of every
pixel, one bit at a time, in row-major pixel order.

Wire format: [32-bit header = message length in bytes][UTF-8 payload].
A length-prefix header is used instead of an end-of-message delimiter
because a delimiter can, in principle, occur inside the message data
itself (a real risk once we hide arbitrary bytes such as RSA
ciphertext hex), silently truncating the extracted message. The
header removes that risk entirely and lets extraction read back
exactly the bits it needs -- nothing more.

Text is UTF-8 encoded before embedding, so Hindi/Devanagari and any
other Unicode text round-trips correctly (a raw ord(char) approach
breaks for any character above code point 255).
"""
import os
import numpy as np
from PIL import Image

HEADER_BITS = 32  # bits used to store the message's byte-length
_LOSSY_EXTENSIONS = {'.jpg', '.jpeg'}


def _check_lossless_target(path):
    """Saving to a lossy format (e.g. JPEG) re-compresses pixels and
    destroys the hidden LSB data. The paper itself notes lossless
    formats are required for steganography -- enforce that here."""
    ext = os.path.splitext(path)[1].lower()
    if ext in _LOSSY_EXTENSIONS:
        raise ValueError(
            f"Output format '{ext}' uses lossy compression and will destroy "
            "the hidden data on save. Use a lossless format instead, e.g. "
            ".png, .bmp, or .tiff."
        )


def _text_to_bits(text):
    data = text.encode('utf-8')
    header = format(len(data), f'0{HEADER_BITS}b')
    payload = ''.join(format(b, '08b') for b in data)
    return header + payload


def _bits_to_bytes(bits):
    n = len(bits) - (len(bits) % 8)
    return bytes(int(bits[i:i + 8], 2) for i in range(0, n, 8))


def embed_lsb(image_path, secret_text, output_path):
    """Hide secret_text inside image_path's pixel LSBs, save to output_path."""
    _check_lossless_target(output_path)

    img = Image.open(image_path).convert('RGB')
    arr = np.array(img)  # (H, W, 3) uint8, contiguous
    flat = arr.reshape(-1)  # view, not a copy

    bits = _text_to_bits(secret_text)
    n_bits = len(bits)
    if n_bits > flat.size:
        max_bytes = (flat.size - HEADER_BITS) // 8
        raise ValueError(
            f"Message too long for this image. Max ~{max_bytes} bytes "
            f"of UTF-8 text, got {len(secret_text.encode('utf-8'))}."
        )

    bit_arr = np.frombuffer(bits.encode('ascii'), dtype=np.uint8) - ord('0')
    flat[:n_bits] = (flat[:n_bits] & 0xFE) | bit_arr

    stego_img = Image.fromarray(arr, 'RGB')
    stego_img.save(output_path)
    return stego_img


def extract_lsb(image_path):
    """Recover the hidden text message from a stego image."""
    img = Image.open(image_path).convert('RGB')
    arr = np.array(img)
    flat = arr.reshape(-1)

    if flat.size < HEADER_BITS:
        raise ValueError("Image too small to contain a valid message header.")

    header_bits = (flat[:HEADER_BITS] & 1).astype(np.uint8)
    header_str = header_bits.astype('S1').tobytes().decode('ascii')
    n_bytes = int(header_str, 2)
    payload_bits_needed = n_bytes * 8

    if HEADER_BITS + payload_bits_needed > flat.size:
        raise ValueError(
            "Corrupted stego image or wrong key/image: the declared message "
            "length exceeds this image's capacity."
        )

    payload = flat[HEADER_BITS:HEADER_BITS + payload_bits_needed]
    payload_bits = (payload & 1).astype(np.uint8)
    bits_str = payload_bits.astype('S1').tobytes().decode('ascii')
    data = _bits_to_bytes(bits_str)
    return data.decode('utf-8', errors='replace')
