"""Unit tests for capture helpers, paragraph formatting, and audio buffering."""

from __future__ import annotations

import unittest

import numpy as np

from capture import (
    LiveCaptionStitcher,
    detect_platform_from_url,
    format_plain_note_paragraphs,
    normalize_stream_url,
)
from refiner import basic_local_cleanup, refine_note_text
from transcriber import (
    SAMPLE_RATE,
    SessionAudioBuffer,
    format_segments_as_note,
    normalize_language,
)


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

    def test_live_caption_stitcher(self) -> None:
        s = LiveCaptionStitcher()
        # Initial caption + trailing revision
        s.update("My friend Philip came to the UK for the first")
        s.update("My friend Philip came to the UK for the first time this year.")
        self.assertEqual(s.get_text(), "My friend Philip came to the UK for the first time this year.")

        # Rolling scroll (beginning scrolled off, new text added at end)
        s.update("came to the UK for the first time this year. And of course I helped him settle in.")
        self.assertEqual(
            s.get_text(),
            "My friend Philip came to the UK for the first time this year. And of course I helped him settle in.",
        )

        # Completely new video / reset -> paragraph break
        s.update("Now let's talk about something completely different today.")
        self.assertEqual(
            s.get_text(),
            "My friend Philip came to the UK for the first time this year. And of course I helped him settle in.\n\nNow let's talk about something completely different today.",
        )

    def test_format_plain_note_paragraphs(self) -> None:
        text = "Sentence one. Sentence two. Sentence three. Sentence four."
        formatted = format_plain_note_paragraphs(text, max_chars_per_paragraph=30)
        self.assertIn("\n\n", formatted)


class TestTranscriberHelpers(unittest.TestCase):
    def test_normalize_language(self) -> None:
        self.assertEqual(normalize_language(None), "en")
        self.assertEqual(normalize_language("en"), "en")
        self.assertIsNone(normalize_language("auto"))
        self.assertIsNone(normalize_language(""))

    def test_format_segments_as_note(self) -> None:
        segs = [
            (0.0, 2.0, "Hello everyone."),
            (2.2, 4.5, "Welcome to the stream."),
            (7.0, 9.5, "Now let's talk about a new topic."),
        ]
        note = format_segments_as_note(segs, paragraph_pause_seconds=1.6)
        self.assertEqual(
            note,
            "Hello everyone. Welcome to the stream.\n\nNow let's talk about a new topic.",
        )

    def test_session_audio_buffer(self) -> None:
        buf = SessionAudioBuffer()
        try:
            a = np.ones(SAMPLE_RATE, dtype=np.float32) * 0.25
            b = np.ones(SAMPLE_RATE // 2, dtype=np.float32) * -0.25
            buf.append(a)
            buf.append(b)
            self.assertAlmostEqual(buf.duration_seconds, 1.5, places=3)
            combined = buf.read_all()
            self.assertEqual(combined.size, SAMPLE_RATE + SAMPLE_RATE // 2)
        finally:
            buf.cleanup()


class TestRefiner(unittest.TestCase):
    def test_basic_local_cleanup(self) -> None:
        raw = "of having a come of having a come nervous system .This is  clean."
        cleaned = basic_local_cleanup(raw)
        self.assertEqual(cleaned, "of having a come nervous system. This is clean.")

    def test_refine_local_provider(self) -> None:
        res = refine_note_text("the the grocery store .Next sentence.", provider="local")
        self.assertEqual(res.provider, "local")
        self.assertEqual(res.refined_text, "the grocery store. Next sentence.")


if __name__ == "__main__":
    unittest.main()
