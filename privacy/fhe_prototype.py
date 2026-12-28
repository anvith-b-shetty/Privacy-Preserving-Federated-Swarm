"""Prototype demonstration of BFV integer-vector homomorphic addition.

This module uses TenSEAL only to illustrate the encrypted arithmetic data flow.
It is not production-ready federated encryption and does not provide secure
client authentication, key management, aggregation over untrusted parties,
network transport, or privacy guarantees for a real federated-learning system.
"""

from __future__ import annotations

from typing import Sequence

import tenseal as ts


def create_bfv_context(
    poly_modulus_degree: int = 4096,
    coeff_mod_bit_sizes: Sequence[int] = (36, 36, 37),
    plain_modulus: int = 1032193,
) -> ts.Context:
    """Create a secret-bearing BFV context for the demonstration.

    TenSEAL creates the public and secret key material in the context.  The
    secret key remains available in this context so the result can be decrypted.
    """
    if poly_modulus_degree not in (4096, 8192, 16384):
        raise ValueError(
            "poly_modulus_degree must be a TenSEAL/SEAL-supported power of two "
            "(4096, 8192, or 16384)"
        )
    if not coeff_mod_bit_sizes:
        raise ValueError("coeff_mod_bit_sizes must contain at least one value")
    if plain_modulus <= 1:
        raise ValueError("plain_modulus must be greater than one")

    context = ts.context(
        ts.SCHEME_TYPE.BFV,
        poly_modulus_degree=poly_modulus_degree,
        coeff_mod_bit_sizes=list(coeff_mod_bit_sizes),
        plain_modulus=plain_modulus,
    )
    return context


def create_public_context(secret_context: ts.Context) -> ts.Context:
    """Create a public-only context copy suitable for encryption.

    The original context retains its secret key, while this copy is safe to use
    where a public key is needed for encryption.
    """
    public_context = secret_context.copy()
    public_context.make_context_public()
    return public_context


def encrypt_integer_vector(
    public_context: ts.Context,
    values: Sequence[int],
) -> ts.BFVVector:
    """Encrypt a sequence of integer model-weight values."""
    if not values:
        raise ValueError("values must contain at least one integer")
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in values):
        raise TypeError("all model-weight values must be integers")

    return ts.bfv_vector(public_context, list(values))


def add_encrypted_vectors(
    first: ts.BFVVector,
    second: ts.BFVVector,
) -> ts.BFVVector:
    """Add two encrypted vectors element-wise while they remain encrypted."""
    if first.size() != second.size():
        raise ValueError("encrypted vectors must have the same length")
    return first + second


def decrypt_integer_vector(
    encrypted: ts.BFVVector,
    secret_context: ts.Context,
) -> list[int]:
    """Decrypt an encrypted BFV vector using the secret-bearing context."""
    if secret_context.is_public():
        raise ValueError("secret_context must contain the secret key")
    return encrypted.decrypt(secret_context.secret_key())


def demonstrate_bfv_addition() -> tuple[list[int], list[int], list[int]]:
    """Encrypt, homomorphically add, and decrypt two small integer vectors."""
    secret_context = create_bfv_context()
    public_context = create_public_context(secret_context)

    first_weights = [10, -3, 7, 2]
    second_weights = [4, 8, -5, 11]

    encrypted_first = encrypt_integer_vector(public_context, first_weights)
    encrypted_second = encrypt_integer_vector(public_context, second_weights)
    encrypted_sum = add_encrypted_vectors(encrypted_first, encrypted_second)
    decrypted_sum = decrypt_integer_vector(encrypted_sum, secret_context)

    return first_weights, second_weights, decrypted_sum


if __name__ == "__main__":
    prototype_first, prototype_second, prototype_sum = demonstrate_bfv_addition()
    expected_sum = [
        first + second
        for first, second in zip(prototype_first, prototype_second)
    ]

    print("Prototype BFV encrypted integer-vector addition")
    print(f"Vector 1: {prototype_first}")
    print(f"Vector 2: {prototype_second}")
    print(f"Decrypted sum: {prototype_sum}")
    print(f"Expected sum:  {expected_sum}")
    print("Prototype status: not production-ready federated encryption")
