"""
RSA key generation, encryption and decryption — Section III.B of the
paper. Follows the same 9-step procedure described there:
  1. Choose two primes x, y
  2. n = x * y
  3. phi(n) = (x-1)(y-1)
  4. Choose e coprime to phi(n)
  5. d = e^-1 mod phi(n)
  6. Public key  = (e, n)
  7. Private key = (d, n)
  8. Encrypt: C = M^e mod n
  9. Decrypt: M = C^d mod n
"""
from sympy import randprime, nextprime, mod_inverse


def generate_prime(bits):
    """Generate a random prime with the given bit length using sympy's
    randprime, which is faster than a manual random-guess-and-check loop."""
    low = 1 << (bits - 1)
    high = (1 << bits) - 1
    return randprime(low, high)


def generate_keypair(bits=256):
    """Generate a (public, private) RSA key pair. n has ~2*bits bits."""
    p = generate_prime(bits)
    q = generate_prime(bits)
    while q == p:
        q = generate_prime(bits)

    n = p * q
    phi = (p - 1) * (q - 1)

    e = 65537
    while phi % e == 0:
        e = nextprime(e)

    d = mod_inverse(e, phi)
    return (e, n), (d, n)  # public, private


def encrypt_int(m, pub):
    e, n = pub
    return pow(m, e, n)


def decrypt_int(c, priv):
    d, n = priv
    return pow(c, d, n)


def encrypt_text(text, pub):
    """Encrypt text character-by-character -> list of cipher integers."""
    return [encrypt_int(ord(ch), pub) for ch in text]


def decrypt_text(cipher_list, priv):
    """Decrypt a list of cipher integers back into text.

    With the wrong private key, M = C^d mod n lands on an essentially
    random value in [0, n-1]. Since n can be far larger than the valid
    Unicode range (0x10FFFF), chr(M) can raise an OverflowError/
    ValueError with a cryptic low-level message. Surface a clear one
    instead so a wrong-key mistake is obvious rather than a stack trace.
    """
    chars = []
    for c in cipher_list:
        m = decrypt_int(c, priv)
        try:
            chars.append(chr(m))
        except (ValueError, OverflowError):
            raise ValueError(
                "Decryption produced an invalid character -- this almost "
                "always means the wrong private key (or corrupted "
                "ciphertext) was used."
            )
    return ''.join(chars)
