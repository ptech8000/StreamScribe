"""Unit tests for TranscriptStore (user_data_tiktok.json storage)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from storage import TranscriptStore, sanitize_platform


class TestTranscriptStore(unittest.TestCase):
    def test_sanitize_platform(self) -> None:
        self.assertEqual(sanitize_platform("TikTok Live!"), "tiktok_live")
        self.assertEqual(sanitize_platform("  tiktok "), "tiktok")
        self.assertEqual(sanitize_platform(""), "tiktok")

    def test_create_append_and_end_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TranscriptStore(data_dir=tmp)
            session, path = store.create_session(
                platform="tiktok",
                source_type="stream_url",
                creator="@demo_user",
                title="Testing Live",
                source_url="https://www.tiktok.com/@demo_user/live",
                model="base",
            )
            self.assertEqual(path.name, "user_data_tiktok.json")
            self.assertTrue(path.exists())

            seg1 = store.append_segment(
                path=path,
                session_id=session["session_id"],
                text="Hello   everyone!",
                offset_seconds=2.5,
                duration_seconds=3.0,
                language="en",
                confidence=0.92,
                platform="tiktok",
            )
            seg2 = store.append_segment(
                path=path,
                session_id=session["session_id"],
                text="Welcome to the stream.",
                offset_seconds=5.5,
                duration_seconds=2.8,
                language="en",
                confidence=0.95,
                platform="tiktok",
            )
            self.assertIsNotNone(seg1)
            self.assertIsNotNone(seg2)
            self.assertEqual(seg1["text"], "Hello everyone!")

            # Empty text should be ignored
            ignored = store.append_segment(
                path=path,
                session_id=session["session_id"],
                text="   ",
                offset_seconds=8.0,
                duration_seconds=1.0,
                platform="tiktok",
            )
            self.assertIsNone(ignored)

            store.end_session(path=path, session_id=session["session_id"], platform="tiktok")

            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            self.assertEqual(raw["platform"], "tiktok")
            self.assertEqual(raw["total_sessions"], 1)
            self.assertEqual(raw["total_segments"], 2)
            saved_session = raw["sessions"][0]
            self.assertIsNotNone(saved_session["ended_at"])
            self.assertEqual(saved_session["full_transcript"], "Hello everyone! Welcome to the stream.")
            self.assertEqual(len(saved_session["segments"]), 2)


if __name__ == "__main__":
    unittest.main()
