import socket
import unittest
from unittest.mock import patch

from backend.loader import is_safe_public_url


class TestLoaderURLValidation(unittest.TestCase):
    def test_blocks_unsafe_schemes_and_local_hosts(self):
        self.assertFalse(is_safe_public_url("file:///etc/passwd"))
        self.assertFalse(is_safe_public_url("ftp://example.com/file"))
        self.assertFalse(is_safe_public_url("http://localhost:6379"))
        self.assertFalse(is_safe_public_url("http://127.0.0.1:8000/secret"))
        self.assertFalse(is_safe_public_url("http://169.254.169.254/latest/meta-data/"))
        self.assertFalse(is_safe_public_url("http://10.0.0.5/internal"))

    def test_allows_public_ip(self):
        fake_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]
        with patch("backend.loader.socket.getaddrinfo", return_value=fake_dns):
            self.assertTrue(is_safe_public_url("https://example.com/article"))


if __name__ == "__main__":
    unittest.main()
