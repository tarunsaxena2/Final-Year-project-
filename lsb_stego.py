"""
Least Significant Bit (LSB) steganography — Section III.A of the paper.

Embeds a secret text message into the LSB of each RGB channel of every
pixel, one bit at a time, in row-major pixel order. A 16-bit delimiter
marks the end of the hidden message so extraction knows where to stop.
"""
from PIL import Image

DELIMITER = '1111111111111110'  # 16-bit end-of-message marker


def _text_to_bits(text):
    bits = ''.join(format(ord(c), '08b') for c in text)
    return bits + DELIMITER


def _bits_to_text(bits):
    chars = []
    for i in range(0, len(bits), 8):
        byte = bits[i:i + 8]
        if len(byte) < 8:
            break
        chars.append(chr(int(byte, 2)))
    return ''.join(chars)


def embed_lsb(image_path, secret_text, output_path):
    """Hide secret_text inside image_path's pixel LSBs, save to output_path."""
    img = Image.open(image_path).convert('RGB')
    pixels = list(img.getdata())
    bits = _text_to_bits(secret_text)

    capacity = len(pixels) * 3
    if len(bits) > capacity:
        raise ValueError(
            f"Message too long for this image. Max ~{capacity // 8} chars, "
            f"got {len(secret_text)}."
        )

    new_pixels = []
    bit_idx = 0
    for pixel in pixels:
        if bit_idx >= len(bits):
            new_pixels.append(pixel)
            continue
        r, g, b = pixel
        channels = [r, g, b]
        for c in range(3):
            if bit_idx < len(bits):
                channels[c] = (channels[c] & ~1) | int(bits[bit_idx])
                bit_idx += 1
        new_pixels.append(tuple(channels))

    stego_img = Image.new('RGB', img.size)
    stego_img.putdata(new_pixels)
    stego_img.save(output_path)
    return stego_img


def extract_lsb(image_path):
    """Recover the hidden text message from a stego image."""
    img = Image.open(image_path).convert('RGB')
    pixels = list(img.getdata())
    bits = ''
    for pixel in pixels:
        for c in range(3):
            bits += str(pixel[c] & 1)
            if bits.endswith(DELIMITER):
                return _bits_to_text(bits[:-len(DELIMITER)])
    return _bits_to_text(bits)
