import unittest

from crypto import decrypt_blob, encrypt_blob, is_encrypted


class CryptoTests(unittest.TestCase):
    def test_encrypts_and_decrypts_text_tokens(self):
        stored = encrypt_blob("github-secret-token")

        self.assertTrue(is_encrypted(stored))
        self.assertNotIn("github-secret-token", stored)
        self.assertEqual(decrypt_blob(stored), b"github-secret-token")

    def test_optional_tokens_remain_null(self):
        self.assertIsNone(encrypt_blob(None))
        self.assertIsNone(decrypt_blob(None))
        self.assertFalse(is_encrypted(None))

    def test_legacy_plaintext_values_remain_readable_for_migration(self):
        self.assertFalse(is_encrypted("legacy-token"))
        self.assertEqual(decrypt_blob("legacy-token"), b"legacy-token")


if __name__ == "__main__":
    unittest.main()
