"""Thread-safe, atomic JSON storage for live video transcripts (e.g., user_data_tiktok.json)."""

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


class TranscriptStore:
    """Manages structured transcript JSON files with atomic writes."""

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
        if path.exists():
            try:
                with path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and isinstance(data.get("sessions"), list):
                    return data
            except (json.JSONDecodeError, OSError):
                pass
        return {
            "platform": sanitize_platform(platform),
            "created_at": utc_now_iso(),
            "updated_at": utc_now_iso(),
            "total_sessions": 0,
            "total_segments": 0,
            "sessions": [],
        }

    def _write_atomic_unlocked(self, path: Path, data: dict[str, Any]) -> None:
        data["updated_at"] = utc_now_iso()
        sessions = data.get("sessions", [])
        data["total_sessions"] = len(sessions)
        data["total_segments"] = sum(len(s.get("segments", [])) for s in sessions)

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)

    def create_session(
        self,
        *,
        platform: str = "tiktok",
        source_type: str = "browser_tab",
        creator: str = "",
        title: str = "",
        source_url: str = "",
        model: str = "base",
        language: str | None = None,
        output_file: str | Path | None = None,
    ) -> tuple[dict[str, Any], Path]:
        platform_clean = sanitize_platform(platform)
        path = self.resolve_path(platform_clean, output_file)
        session_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        session: dict[str, Any] = {
            "session_id": session_id,
            "platform": platform_clean,
            "creator": creator.strip(),
            "title": title.strip(),
            "source_type": source_type,
            "source_url": source_url.strip(),
            "started_at": utc_now_iso(),
            "ended_at": None,
            "model": model,
            "language": language or "auto",
            "full_transcript": "",
            "segments": [],
        }
        with self._lock:
            data = self._read_unlocked(path, platform_clean)
            data["sessions"].append(session)
            self._write_atomic_unlocked(path, data)
        return session, path

    def append_segment(
        self,
        *,
        path: Path,
        session_id: str,
        text: str,
        offset_seconds: float,
        duration_seconds: float,
        language: str | None = None,
        confidence: float | None = None,
        platform: str = "tiktok",
    ) -> dict[str, Any] | None:
        cleaned = " ".join(text.strip().split())
        if not cleaned:
            return None

        with self._lock:
            data = self._read_unlocked(path, platform)
            session = next((s for s in data["sessions"] if s.get("session_id") == session_id), None)
            if session is None:
                return None

            segments = session.setdefault("segments", [])
            segment = {
                "id": len(segments) + 1,
                "timestamp": utc_now_iso(),
                "offset_seconds": round(float(offset_seconds), 2),
                "duration_seconds": round(float(duration_seconds), 2),
                "text": cleaned,
                "language": language or session.get("language") or "auto",
                "confidence": round(float(confidence), 3) if confidence is not None else None,
            }
            segments.append(segment)
            if language and session.get("language") in (None, "", "auto"):
                session["language"] = language
            session["full_transcript"] = " ".join(s["text"] for s in segments)
            self._write_atomic_unlocked(path, data)
            return segment

    def end_session(self, *, path: Path, session_id: str, platform: str = "tiktok") -> None:
        with self._lock:
            data = self._read_unlocked(path, platform)
            session = next((s for s in data["sessions"] if s.get("session_id") == session_id), None)
            if session is not None:
                session["ended_at"] = utc_now_iso()
                self._write_atomic_unlocked(path, data)

    def read_file(self, path: Path, platform: str = "tiktok") -> dict[str, Any]:
        with self._lock:
            return self._read_unlocked(path, platform)

    def list_files(self) -> list[dict[str, Any]]:
        files: list[dict[str, Any]] = []
        for p in sorted(self.data_dir.glob("*.json")):
            try:
                data = self.read_file(p, p.stem.replace("user_data_", ""))
                files.append(
                    {
                        "filename": p.name,
                        "path": str(p.resolve()),
                        "platform": data.get("platform", ""),
                        "total_sessions": data.get("total_sessions", len(data.get("sessions", []))),
                        "total_segments": data.get("total_segments", 0),
                        "updated_at": data.get("updated_at"),
                        "size_bytes": p.stat().st_size,
                    }
                )
            except OSError:
                continue
        return files
