"""Unit tests for TranscriptStore (clean note JSON storage and exports)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from storage import (
    TranscriptStore,
    export_jsonl,
    export_markdown,
    export_txt,
    sanitize_platform,
)


class TestTranscriptStore(unittest.TestCase):
    def test_sanitize_platform(self) -> None:
        self.assertEqual(sanitize_platform("TikTok Live!"), "tiktok_live")
        self.assertEqual(sanitize_platform("  tiktok "), "tiktok")
        self.assertEqual(sanitize_platform(""), "tiktok")

    def test_create_draft_finalize_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TranscriptStore(data_dir=tmp)
            note, path = store.create_note(
                platform="tiktok",
                source_type="browser_tab",
                creator="@demo_user",
                title="Testing Live",
                model="base",
                language="en",
            )
            self.assertEqual(path.name, "user_data_tiktok.json")
            self.assertTrue(path.exists())
            self.assertEqual(note["status"], "recording")

            # Live preview drafts
            store.append_draft_text(
                path=path,
                note_id=note["id"],
                text="Hello   everyone!",
                duration_seconds=5.0,
                language="en",
                platform="tiktok",
            )
            # Empty text should be ignored
            ignored = store.append_draft_text(
                path=path,
                note_id=note["id"],
                text="   ",
                duration_seconds=6.0,
                platform="tiktok",
            )
            self.assertIsNone(ignored)

            # Finalize with full-audio clean note
            final_text = (
                "Hello everyone, welcome to the live session.\n\n"
                "Today we are talking about building clean datasets for model training."
            )
            saved = store.finalize_note(
                path=path,
                note_id=note["id"],
                full_text=final_text,
                duration_seconds=42.5,
                language="en",
                platform="tiktok",
            )
            self.assertIsNotNone(saved)
            self.assertEqual(saved["status"], "finalized")
            self.assertEqual(saved["note"], final_text)
            self.assertEqual(saved["word_count"], 18)

            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            self.assertEqual(raw["platform"], "tiktok")
            self.assertEqual(raw["total_notes"], 1)
            self.assertEqual(raw["total_words"], 18)
            self.assertNotIn("segments", raw["notes"][0])

            # JSONL export
            jsonl_out = export_jsonl(raw).strip().splitlines()
            self.assertEqual(len(jsonl_out), 1)
            row = json.loads(jsonl_out[0])
            self.assertEqual(row["text"], final_text)
            self.assertEqual(row["creator"], "@demo_user")

            # Markdown & TXT exports
            md_out = export_markdown(raw)
            self.assertIn("## Testing Live", md_out)
            self.assertIn("building clean datasets", md_out)

            txt_out = export_txt(raw)
            self.assertIn("Testing Live (@demo_user)", txt_out)
            self.assertIn("building clean datasets", txt_out)

    def test_legacy_sessions_auto_migration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "user_data_tiktok.json"
            legacy = {
                "platform": "tiktok",
                "created_at": "2026-01-01T00:00:00+00:00",
                "updated_at": "2026-01-01T00:05:00+00:00",
                "total_sessions": 1,
                "total_segments": 1,
                "sessions": [
                    {
                        "session_id": "20260101_000000_abc123",
                        "platform": "tiktok",
                        "creator": "@legacy",
                        "title": "Old Note",
                        "started_at": "2026-01-01T00:00:00+00:00",
                        "ended_at": "2026-01-01T00:05:00+00:00",
                        "model": "base",
                        "language": "en",
                        "full_transcript": "This is a legacy transcript.",
                        "segments": [{"id": 1, "offset_seconds": 0.0, "duration_seconds": 5.0, "text": "This is a legacy transcript."}],
                    }
                ],
            }
            p.write_text(json.dumps(legacy), encoding="utf-8")
            store = TranscriptStore(data_dir=tmp)
            migrated = store.read_file(p, "tiktok")
            self.assertEqual(migrated["total_notes"], 1)
            self.assertEqual(migrated["notes"][0]["note"], "This is a legacy transcript.")
            self.assertEqual(migrated["notes"][0]["creator"], "@legacy")

    def test_save_edited_note(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TranscriptStore(data_dir=tmp)
            note, path = store.create_note(platform="tiktok", creator="@demo", title="Draft")
            updated = store.save_edited_note(
                path=path,
                note_id=note["id"],
                text="Refined clean training note.",
                refined=True,
                platform="tiktok",
            )
            self.assertIsNotNone(updated)
            self.assertEqual(updated["note"], "Refined clean training note.")
            self.assertEqual(updated["word_count"], 4)
            self.assertTrue(updated["refined"])


if __name__ == "__main__":
    unittest.main()
