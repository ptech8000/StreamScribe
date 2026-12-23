"""Thread-safe, atomic JSON storage for clean full-note transcripts and training exports."""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sanitize_platform(platform: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (platform or "tiktok").strip().lower()).strip("_")
    return cleaned or "tiktok"


def default_output_path(data_dir: Path, platform: str = "tiktok") -> Path:
    return data_dir / f"user_data_{sanitize_platform(platform)}.json"


def count_words(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def _convert_legacy_session(session: dict[str, Any], default_platform: str) -> dict[str, Any]:
    """Convert an older segment-based session dict into the clean full-note schema."""
    note_text = (session.get("full_transcript") or "").strip()
    if not note_text and isinstance(session.get("segments"), list):
        note_text = " ".join(
            (seg.get("text") or "").strip()
            for seg in session["segments"]
            if isinstance(seg, dict) and (seg.get("text") or "").strip()
        ).strip()

    duration = 0.0
    if isinstance(session.get("segments"), list) and session["segments"]:
        last = session["segments"][-1]
        if isinstance(last, dict):
            duration = float(last.get("offset_seconds") or 0.0) + float(last.get("duration_seconds") or 0.0)

    return {
        "id": session.get("session_id") or f"legacy_{uuid.uuid4().hex[:6]}",
        "platform": sanitize_platform(session.get("platform") or default_platform),
        "creator": (session.get("creator") or "").strip(),
        "title": (session.get("title") or "").strip(),
        "source_type": session.get("source_type") or "browser_tab",
        "source_url": (session.get("source_url") or "").strip(),
        "date": session.get("started_at") or utc_now_iso(),
        "ended_at": session.get("ended_at"),
        "duration_seconds": round(duration, 2),
        "language": session.get("language") or "en",
        "model": session.get("model") or "base",
        "word_count": count_words(note_text),
        "status": "finalized" if session.get("ended_at") else "recording",
        "note": note_text,
    }


def export_jsonl(data: dict[str, Any]) -> str:
    """Export notes as training-ready JSONL (one clean JSON object per line)."""
    lines: list[str] = []
    for n in data.get("notes", []):
        text = (n.get("note") or "").strip()
        if not text:
            continue
        record = {
            "id": n.get("id", ""),
            "platform": n.get("platform", data.get("platform", "")),
            "creator": n.get("creator", ""),
            "title": n.get("title", ""),
            "date": n.get("date", ""),
            "language": n.get("language", "en"),
            "word_count": n.get("word_count", count_words(text)),
            "text": text,
        }
        lines.append(json.dumps(record, ensure_ascii=False))
    return "\n".join(lines) + ("\n" if lines else "")


def export_markdown(data: dict[str, Any]) -> str:
    """Export notes as a formatted Markdown document."""
    platform = data.get("platform", "transcripts")
    blocks: list[str] = [f"# {platform.title()} Notes\n"]
    for idx, n in enumerate(data.get("notes", []), start=1):
        text = (n.get("note") or "").strip()
        if not text:
            continue
        heading = n.get("title") or n.get("creator") or f"Note {idx}"
        meta_parts = []
        if n.get("creator"):
            meta_parts.append(f"**Creator:** {n['creator']}")
        if n.get("date"):
            meta_parts.append(f"**Date:** {n['date']}")
        if n.get("language"):
            meta_parts.append(f"**Language:** {n['language']}")
        if n.get("duration_seconds"):
            meta_parts.append(f"**Duration:** {n['duration_seconds']}s")
        meta_line = " | ".join(meta_parts)

        block = f"## {heading}\n"
        if meta_line:
            block += f"{meta_line}\n"
        block += f"\n{text}\n"
        blocks.append(block)
    return "\n---\n\n".join(blocks)


def export_txt(data: dict[str, Any]) -> str:
    """Export notes as clean plain text."""
    blocks: list[str] = []
    for idx, n in enumerate(data.get("notes", []), start=1):
        text = (n.get("note") or "").strip()
        if not text:
            continue
        header_parts = [n.get("title") or n.get("creator") or f"Note {idx}"]
        if n.get("creator") and n.get("title"):
            header_parts.append(f"({n['creator']})")
        if n.get("date"):
            header_parts.append(f"[{n['date']}]")
        blocks.append(f"{' '.join(header_parts)}\n\n{text}")
    return "\n\n" + ("\n\n" + "=" * 60 + "\n\n").join(blocks).strip() + ("\n" if blocks else "")


class TranscriptStore:
    """Manages structured full-note transcript JSON files with atomic writes."""

    def __init__(self, data_dir: str | Path = "data") -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def resolve_path(self, platform: str = "tiktok", output_file: str | Path | None = None) -> Path:
        if output_file:
            p = Path(output_file)
            if not p.is_absolute():
                p = self.data_dir / p if len(p.parts) == 1 else Path.cwd() / p
            p.parent.mkdir(parents=True, exist_ok=True)
            return p
        return default_output_path(self.data_dir, platform)

    def _read_unlocked(self, path: Path, platform: str) -> dict[str, Any]:
        platform_clean = sanitize_platform(platform)
        if path.exists():
            try:
                with path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    if isinstance(data.get("notes"), list):
                        return data
                    # Auto-migrate legacy segment-based sessions to clean notes
                    if isinstance(data.get("sessions"), list):
                        notes = [_convert_legacy_session(s, platform_clean) for s in data["sessions"] if isinstance(s, dict)]
                        return {
                            "platform": sanitize_platform(data.get("platform") or platform_clean),
                            "created_at": data.get("created_at") or utc_now_iso(),
                            "updated_at": data.get("updated_at") or utc_now_iso(),
                            "total_notes": len(notes),
                            "total_words": sum(n.get("word_count", 0) for n in notes),
                            "notes": notes,
                        }
            except (json.JSONDecodeError, OSError):
                pass
        return {
            "platform": platform_clean,
            "created_at": utc_now_iso(),
            "updated_at": utc_now_iso(),
            "total_notes": 0,
            "total_words": 0,
            "notes": [],
        }

    def _write_atomic_unlocked(self, path: Path, data: dict[str, Any]) -> None:
        data["updated_at"] = utc_now_iso()
        notes = data.get("notes", [])
        data["total_notes"] = len(notes)
        data["total_words"] = sum(int(n.get("word_count", count_words(n.get("note", "")))) for n in notes)

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)

    def create_note(
        self,
        *,
        platform: str = "tiktok",
        source_type: str = "browser_tab",
        creator: str = "",
        title: str = "",
        source_url: str = "",
        model: str = "base",
        language: str | None = "en",
        output_file: str | Path | None = None,
    ) -> tuple[dict[str, Any], Path]:
        platform_clean = sanitize_platform(platform)
        path = self.resolve_path(platform_clean, output_file)
        note_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        note: dict[str, Any] = {
            "id": note_id,
            "platform": platform_clean,
            "creator": creator.strip(),
            "title": title.strip(),
            "source_type": source_type,
            "source_url": source_url.strip(),
            "date": utc_now_iso(),
            "ended_at": None,
            "duration_seconds": 0.0,
            "language": (language or "auto").strip() or "auto",
            "model": model,
            "word_count": 0,
            "status": "recording",
            "note": "",
        }
        with self._lock:
            data = self._read_unlocked(path, platform_clean)
            data["notes"].append(note)
            self._write_atomic_unlocked(path, data)
        return note, path

    def append_draft_text(
        self,
        *,
        path: Path,
        note_id: str,
        text: str,
        duration_seconds: float | None = None,
        language: str | None = None,
        platform: str = "tiktok",
    ) -> dict[str, Any] | None:
        """Append live preview text to the in-progress note for crash safety."""
        cleaned = " ".join((text or "").strip().split())
        if not cleaned:
            return None

        with self._lock:
            data = self._read_unlocked(path, platform)
            note = next((n for n in data["notes"] if n.get("id") == note_id), None)
            if note is None:
                return None

            existing = (note.get("note") or "").strip()
            note["note"] = f"{existing} {cleaned}".strip() if existing else cleaned
            note["word_count"] = count_words(note["note"])
            if duration_seconds is not None:
                note["duration_seconds"] = round(float(duration_seconds), 2)
            if language and note.get("language") in (None, "", "auto"):
                note["language"] = language
            self._write_atomic_unlocked(path, data)
            return dict(note)

    def update_draft_text(
        self,
        *,
        path: Path,
        note_id: str,
        full_text: str,
        duration_seconds: float | None = None,
        language: str | None = None,
        platform: str = "tiktok",
    ) -> dict[str, Any] | None:
        """Replace the in-progress draft note with the latest stitched Live Caption text."""
        cleaned = (full_text or "").strip()
        if not cleaned:
            return None

        with self._lock:
            data = self._read_unlocked(path, platform)
            note = next((n for n in data["notes"] if n.get("id") == note_id), None)
            if note is None:
                return None

            note["note"] = cleaned
            note["word_count"] = count_words(cleaned)
            if duration_seconds is not None:
                note["duration_seconds"] = round(float(duration_seconds), 2)
            if language and note.get("language") in (None, "", "auto"):
                note["language"] = language
            self._write_atomic_unlocked(path, data)
            return dict(note)

    def finalize_note(
        self,
        *,
        path: Path,
        note_id: str,
        full_text: str | None = None,
        duration_seconds: float | None = None,
        language: str | None = None,
        refined: bool = False,
        platform: str = "tiktok",
    ) -> dict[str, Any] | None:
        """Replace draft text with the finalized (and optionally AI-refined) note."""
        with self._lock:
            data = self._read_unlocked(path, platform)
            note = next((n for n in data["notes"] if n.get("id") == note_id), None)
            if note is None:
                return None

            if full_text is not None:
                cleaned_full = full_text.strip()
                if cleaned_full:
                    note["note"] = cleaned_full

            note["word_count"] = count_words(note.get("note", ""))
            if duration_seconds is not None:
                note["duration_seconds"] = round(float(duration_seconds), 2)
            if language:
                note["language"] = language
            if refined:
                note["refined"] = True
            note["ended_at"] = utc_now_iso()
            note["status"] = "finalized"
            self._write_atomic_unlocked(path, data)
            return dict(note)

    def save_edited_note(
        self,
        *,
        path: Path,
        note_id: str,
        text: str,
        refined: bool | None = None,
        title: str | None = None,
        creator: str | None = None,
        platform: str = "tiktok",
    ) -> dict[str, Any] | None:
        """Save user-edited or AI-refined note text atomically."""
        cleaned = (text or "").strip()
        with self._lock:
            data = self._read_unlocked(path, platform)
            note = next((n for n in data["notes"] if n.get("id") == note_id), None)
            if note is None:
                return None

            note["note"] = cleaned
            note["word_count"] = count_words(cleaned)
            if title is not None:
                note["title"] = title.strip()
            if creator is not None:
                note["creator"] = creator.strip()
            if refined is True:
                note["refined"] = True
            if not note.get("ended_at"):
                note["ended_at"] = utc_now_iso()
            note["status"] = "finalized"
            self._write_atomic_unlocked(path, data)
            return dict(note)

    def read_file(self, path: Path, platform: str = "tiktok") -> dict[str, Any]:
        with self._lock:
            return self._read_unlocked(path, platform)

    def list_files(self) -> list[dict[str, Any]]:
        files: list[dict[str, Any]] = []
        for p in sorted(self.data_dir.glob("*.json")):
            try:
                data = self.read_file(p, p.stem.replace("user_data_", ""))
                notes = data.get("notes", [])
                files.append(
                    {
                        "filename": p.name,
                        "path": str(p.resolve()),
                        "platform": data.get("platform", ""),
                        "total_notes": data.get("total_notes", len(notes)),
                        "total_words": data.get("total_words", sum(n.get("word_count", 0) for n in notes)),
                        "updated_at": data.get("updated_at"),
                        "size_bytes": p.stat().st_size,
                    }
                )
            except OSError:
                continue
        return files
