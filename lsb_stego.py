"""
Least Significant Bit (LSB) steganography — Section III.A of the paper.

Embeds a secret text message into the LSB of each RGB channel of every
pixel, one bit at a time, in row-major pixel order. A 16-bit delimiter
marks the end of the hidden message so extraction knows where to stop.

Optimized with NumPy: embedding/extraction work on the whole pixel
array in vectorized operations instead of per-pixel Python loops, and
delimiter search uses a single C-level string scan instead of an
endswith() check on every bit (which was O(n^2) for large messages).
"""
import numpy as np
from PIL import Image

DELIMITER = '1111111111111110'  # 16-bit end-of-message marker
_DELIM_LEN = len(DELIMITER)


def _text_to_bits(text):
    return ''.join(format(ord(c), '08b') for c in text) + DELIMITER


def _bits_to_text(bits):
    n = len(bits) - (len(bits) % 8)
    return ''.join(chr(int(bits[i:i + 8], 2)) for i in range(0, n, 8))


def embed_lsb(image_path, secret_text, output_path):
    """Hide secret_text inside image_path's pixel LSBs, save to output_path."""
    img = Image.open(image_path).convert('RGB')
    arr = np.array(img)  # (H, W, 3) uint8, contiguous
    flat = arr.reshape(-1)  # view, not a copy

    bits = _text_to_bits(secret_text)
    n_bits = len(bits)
    if n_bits > flat.size:
        raise ValueError(
            f"Message too long for this image. Max ~{flat.size // 8} chars, "
            f"got {len(secret_text)}."
        )

    # Vectorized: turn the bit-string into a 0/1 uint8 array in one shot,
    # then clear the LSB of the first n_bits values and OR the bits in.
    bit_arr = np.frombuffer(bits.encode('ascii'), dtype=np.uint8) - ord('0')
    flat[:n_bits] = (flat[:n_bits] & 0xFE) | bit_arr

    stego_img = Image.fromarray(arr, 'RGB')
    stego_img.save(output_path)
    return stego_img


def extract_lsb(image_path):
    """Recover the hidden text message from a stego image.

    Scans in exponentially growing chunks (vectorized per chunk with
    NumPy) so short messages hidden in large images are found almost
    immediately, without ever converting the whole image to bits."""
    img = Image.open(image_path).convert('RGB')
    arr = np.array(img)
    flat = arr.reshape(-1)
    total = flat.size

    bits = ''
    scanned = 0
    chunk = 4096
    while scanned < total:
        take = min(chunk, total - scanned)
        segment = (flat[scanned:scanned + take] & 1).astype(np.uint8)
        bits += segment.astype('S1').tobytes().decode('ascii')

        end = bits.find(DELIMITER)
        if end != -1:
            return _bits_to_text(bits[:end])

        scanned += take
        chunk *= 2  # grow the window so total work stays ~O(message size)

    return _bits_to_text(bits)
