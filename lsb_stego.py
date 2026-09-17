"""
Technique 1: LSB (Least Significant Bit) Steganography
Paper Section III.A — Least Significant Bit based Technique

Embedding steps (paper):
1. Inspect original image + text message to hide.
2. Convert text into binary.
3. Determine LSB for every pixel.
4. Replace LSB of the image with each secret-message bit.
5. Produce stego image.
"""

from PIL import Image

# 16-bit delimiter marking the end of the hidden message
DELIMITER = '1111111111111110'


def _text_to_bits(text: str) -> str:
    """Convert text to an 8-bit binary string per character + end delimiter."""
    bits = ''.join(format(ord(c), '08b') for c in text)
    return bits + DELIMITER


def embed_lsb(image_path: str, secret_text: str, output_path: str) -> Image.Image:
    """Hide secret_text inside image_path using 1-bit LSB substitution
    across the R, G, B channels of every pixel (paper's Embedding Function)."""
    img = Image.open(image_path).convert('RGB')
    pixels = list(img.getdata())
    bits = _text_to_bits(secret_text)

    capacity = len(pixels) * 3
    if len(bits) > capacity:
        raise ValueError(
            f"Message too long for this image. Max ~{capacity // 8} chars, got {len(secret_text)}"
        )

    new_pixels = []
    bit_idx = 0
    for pixel in pixels:
        channels = list(pixel)
        for c in range(3):
            if bit_idx < len(bits):
                channels[c] = (channels[c] & ~1) | int(bits[bit_idx])
                bit_idx += 1
        new_pixels.append(tuple(channels))
        if bit_idx >= len(bits):
            # remaining pixels stay untouched
            new_pixels.extend(pixels[len(new_pixels):])
            break

    stego_img = Image.new('RGB', img.size)
    stego_img.putdata(new_pixels)
    stego_img.save(output_path)
    return stego_img
