"""Unit tests for capture helpers and FastAPI routes."""

from __future__ import annotations

import unittest

from capture import detect_platform_from_url, normalize_stream_url


class TestCaptureHelpers(unittest.TestCase):
    def test_normalize_stream_url(self) -> None:
        self.assertEqual(normalize_stream_url("@creator123"), "https://www.tiktok.com/@creator123/live")
        self.assertEqual(normalize_stream_url("creator123"), "https://www.tiktok.com/@creator123/live")
        self.assertEqual(
            normalize_stream_url("https://www.tiktok.com/@creator123/live"),
            "https://www.tiktok.com/@creator123/live",
        )
        with self.assertRaises(ValueError):
            normalize_stream_url("   ")

    def test_detect_platform(self) -> None:
        self.assertEqual(detect_platform_from_url("https://www.tiktok.com/@abc/live"), "tiktok")
        self.assertEqual(detect_platform_from_url("https://youtu.be/abc123"), "youtube")
        self.assertEqual(detect_platform_from_url("https://www.twitch.tv/someone"), "twitch")
        self.assertEqual(detect_platform_from_url("https://example.com/live.m3u8"), "live_stream")


if __name__ == "__main__":
    unittest.main()
