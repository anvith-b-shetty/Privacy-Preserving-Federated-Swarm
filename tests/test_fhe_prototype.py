"""Tests for the BFV integer-vector prototype in privacy/fhe_prototype.py."""

import unittest

from privacy.fhe_prototype import (
    add_encrypted_vectors,
    create_bfv_context,
    create_public_context,
    decrypt_integer_vector,
    encrypt_integer_vector,
)


class BFVPrototypeTests(unittest.TestCase):
    """Keep each test independent and exercise the public prototype functions."""

    def setUp(self) -> None:
        self.secret_context = create_bfv_context()
        self.public_context = create_public_context(self.secret_context)

    def test_bfv_context_creation(self) -> None:
        """The helper creates a usable TenSEAL context with secret-key material."""
        context = create_bfv_context()

        self.assertFalse(context.is_public())
        self.assertIsNotNone(context.secret_key())

    def test_public_context_creation_has_no_secret_key(self) -> None:
        """The public-only copy cannot expose its original secret key."""
        public_context = create_public_context(self.secret_context)

        self.assertTrue(public_context.is_public())
        with self.assertRaises(ValueError):
            public_context.secret_key()

    def test_encrypt_and_decrypt_integer_vector(self) -> None:
        """An integer vector can be encrypted and decrypted successfully."""
        values = [10, -3, 7, 2]

        encrypted = encrypt_integer_vector(self.public_context, values)
        decrypted = decrypt_integer_vector(encrypted, self.secret_context)

        self.assertEqual(decrypted, values)

    def test_homomorphic_addition_of_two_encrypted_vectors(self) -> None:
        """Two encrypted vectors remain encrypted while being added."""
        first = encrypt_integer_vector(self.public_context, [10, -3, 7, 2])
        second = encrypt_integer_vector(self.public_context, [4, 8, -5, 11])

        encrypted_sum = add_encrypted_vectors(first, second)

        decrypted = decrypt_integer_vector(encrypted_sum, self.secret_context)
        self.assertEqual(decrypted, [14, 5, 2, 13])

    def test_decrypted_result_matches_element_wise_sum(self) -> None:
        """The decryption result is exactly the element-wise plaintext sum."""
        first_values = [12, -4, 0, 9]
        second_values = [3, 14, -8, 1]

        first = encrypt_integer_vector(self.public_context, first_values)
        second = encrypt_integer_vector(self.public_context, second_values)
        decrypted = decrypt_integer_vector(
            add_encrypted_vectors(first, second),
            self.secret_context,
        )
        expected = [
            first_value + second_value
            for first_value, second_value in zip(first_values, second_values)
        ]

        self.assertEqual(decrypted, expected)

    def test_empty_vector_rejection(self) -> None:
        """Empty integer vectors are rejected before encryption."""
        with self.assertRaisesRegex(ValueError, "at least one"):
            encrypt_integer_vector(self.public_context, [])

    def test_non_integer_input_rejection(self) -> None:
        """Non-integer values and booleans are rejected by the helper."""
        for values in ([1, 2.5, 3], [1, True, 3]):
            with self.subTest(values=values):
                with self.assertRaises(TypeError):
                    encrypt_integer_vector(self.public_context, values)

    def test_encrypted_vector_length_mismatch(self) -> None:
        """Homomorphic addition rejects vectors of different sizes."""
        first = encrypt_integer_vector(self.public_context, [1, 2, 3])
        second = encrypt_integer_vector(self.public_context, [4, 5])

        with self.assertRaisesRegex(ValueError, "same length"):
            add_encrypted_vectors(first, second)

    def test_public_context_cannot_decrypt(self) -> None:
        """Decryption using a public-only context raises ValueError."""
        encrypted = encrypt_integer_vector(self.public_context, [5, 6, 7])

        with self.assertRaises(ValueError):
            decrypt_integer_vector(encrypted, self.public_context)


if __name__ == "__main__":
    unittest.main()
