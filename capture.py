"""Audio capture sources: Windows WASAPI system audio loopback and live stream URLs (TikTok, YouTube, etc.)."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from transcriber import SAMPLE_RATE

ChunkCallback = Callable[[np.ndarray, float, float], None]


@dataclass
class StreamMetadata:
    stream_url: str
    headers: dict[str, str]
    creator: str = ""
    title: str = ""
    platform: str = "tiktok"


def normalize_stream_url(raw_input: str) -> str:
    """Turn a TikTok @username or bare URL into a full stream URL."""
    val = (raw_input or "").strip()
    if not val:
        raise ValueError("Stream URL or @username is required.")
    if val.startswith(("http://", "https://")):
        return val
    handle = val.lstrip("@").strip("/")
    return f"https://www.tiktok.com/@{handle}/live"


def detect_platform_from_url(url: str) -> str:
    lower = url.lower()
    for name in ("tiktok", "youtube", "youtu.be", "twitch", "instagram", "kick", "facebook", "x.com", "twitter"):
        if name in lower:
            return "youtube" if name == "youtu.be" else ("twitter" if name == "x.com" else name)
    return "live_stream"


def get_ffmpeg_executable() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def resolve_live_stream(raw_url: str) -> StreamMetadata:
    """Use yt-dlp to extract the playable media URL and metadata for a live stream."""
    import yt_dlp

    url = normalize_stream_url(raw_url)
    ydl_opts = {
        "format": "bestaudio/best",
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    if not info:
        raise RuntimeError(f"Could not extract stream info from {url}")

    if "entries" in info and info["entries"]:
        info = info["entries"][0]

    media_url = info.get("url")
    if not media_url and info.get("formats"):
        # Pick best audio-capable format
        formats = [f for f in info["formats"] if f.get("url")]
        if formats:
            media_url = formats[-1]["url"]

    if not media_url:
        raise RuntimeError(
            "No playable stream URL found. Make sure the creator is currently live, "
            "or use Browser Tab / System Audio capture instead."
        )

    headers = dict(info.get("http_headers") or {})
    creator = info.get("uploader_id") or info.get("uploader") or info.get("channel") or ""
    if creator and not creator.startswith("@") and "tiktok" in url.lower():
        creator = f"@{creator}"

    return StreamMetadata(
        stream_url=media_url,
        headers=headers,
        creator=str(creator),
        title=str(info.get("title") or ""),
        platform=detect_platform_from_url(url),
    )


def capture_system_audio_loop(
    *,
    chunk_seconds: float,
    stop_event: threading.Event,
    on_chunk: ChunkCallback,
    on_error: Callable[[str], None] | None = None,
) -> None:
    """Capture Windows/OS system speaker output via soundcard WASAPI loopback."""
    com_initialized = False
    if sys.platform == "win32":
        try:
            ctypes.windll.ole32.CoInitialize(None)
            com_initialized = True
        except Exception:
            pass

    try:
        import soundcard as sc

        speaker = sc.default_speaker()
        if speaker is None:
            raise RuntimeError("No default audio output device found.")

        loopback_mic = sc.get_microphone(id=str(speaker.name), include_loopback=True)
        if loopback_mic is None:
            raise RuntimeError(f"Could not open loopback audio device for '{speaker.name}'.")

        frames_per_chunk = max(int(SAMPLE_RATE * chunk_seconds), SAMPLE_RATE)
        started_at = time.monotonic()

        with loopback_mic.recorder(samplerate=SAMPLE_RATE, channels=1) as recorder:
            while not stop_event.is_set():
                chunk_start = time.monotonic() - started_at
                data = recorder.record(numframes=frames_per_chunk)
                if stop_event.is_set():
                    break
                audio_f32 = np.asarray(data, dtype=np.float32).reshape(-1)
                on_chunk(audio_f32, chunk_start, chunk_seconds)
    except Exception as exc:
        if on_error:
            on_error(f"System audio capture error: {exc}")
        else:
            raise
    finally:
        if com_initialized:
            try:
                ctypes.windll.ole32.CoUninitialize()
            except Exception:
                pass


def capture_stream_url_loop(
    *,
    meta: StreamMetadata,
    chunk_seconds: float,
    stop_event: threading.Event,
    on_chunk: ChunkCallback,
    on_error: Callable[[str], None] | None = None,
) -> None:
    """Stream audio from a resolved live stream URL using ffmpeg piped as 16kHz mono float32 PCM."""
    ffmpeg_exe = get_ffmpeg_executable()
    cmd: list[str] = [ffmpeg_exe, "-hide_banner", "-loglevel", "error"]

    if meta.headers:
        header_lines = "".join(f"{k}: {v}\r\n" for k, v in meta.headers.items())
        cmd.extend(["-headers", header_lines])

    cmd.extend(
        [
            "-reconnect",
            "1",
            "-reconnect_streamed",
            "1",
            "-reconnect_delay_max",
            "5",
            "-i",
            meta.stream_url,
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-f",
            "f32le",
            "pipe:1",
        ]
    )

    bytes_per_chunk = max(int(SAMPLE_RATE * chunk_seconds), SAMPLE_RATE) * 4
    proc: subprocess.Popen[bytes] | None = None

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=bytes_per_chunk,
        )
        assert proc.stdout is not None
        started_at = time.monotonic()
        buf = bytearray()

        while not stop_event.is_set():
            needed = bytes_per_chunk - len(buf)
            data = proc.stdout.read(needed)
            if not data:
                break
            buf.extend(data)
            if len(buf) >= bytes_per_chunk:
                raw_chunk = bytes(buf[:bytes_per_chunk])
                del buf[:bytes_per_chunk]
                offset = max(0.0, (time.monotonic() - started_at) - chunk_seconds)
                audio_f32 = np.frombuffer(raw_chunk, dtype=np.float32).copy()
                on_chunk(audio_f32, offset, chunk_seconds)

        if not stop_event.is_set() and proc.poll() not in (0, None):
            err_msg = (proc.stderr.read().decode("utf-8", errors="ignore").strip() if proc.stderr else "")
            if on_error:
                on_error(f"Stream ended or ffmpeg error: {err_msg or f'exit code {proc.returncode}'}")
    except Exception as exc:
        if on_error:
            on_error(f"Stream capture error: {exc}")
        else:
            raise
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
