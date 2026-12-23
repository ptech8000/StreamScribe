"""Audio and caption capture sources: Live Caption (Chrome/Windows), WASAPI loopback, and live stream URLs."""

from __future__ import annotations

import ctypes
import json
import re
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


def _norm_word(w: str) -> str:
    return re.sub(r"[^a-z0-9']+", "", w.lower())


def format_plain_note_paragraphs(text: str, *, max_chars_per_paragraph: int = 550) -> str:
    """Format stitched text into readable paragraphs while preserving explicit paragraph breaks."""
    raw_blocks = [b.strip() for b in re.split(r"\n{2,}", text or "") if b.strip()]
    out_paragraphs: list[str] = []

    for block in raw_blocks:
        cleaned = " ".join(block.split())
        if len(cleaned) <= max_chars_per_paragraph:
            out_paragraphs.append(cleaned)
            continue

        sentences = re.split(r"(?<=[.!?])\s+", cleaned)
        current: list[str] = []
        current_len = 0
        for sent in sentences:
            s = sent.strip()
            if not s:
                continue
            if current and current_len + len(s) + 1 > max_chars_per_paragraph:
                out_paragraphs.append(" ".join(current))
                current = [s]
                current_len = len(s)
            else:
                current.append(s)
                current_len += len(s) + 1
        if current:
            out_paragraphs.append(" ".join(current))

    return "\n\n".join(out_paragraphs).strip()


class LiveCaptionStitcher:
    """Stitches rolling snapshots from Chrome / Windows Live Caption into one unbroken note."""

    def __init__(self) -> None:
        self._committed_parts: list[str] = []
        self._active_snapshot: str = ""

    def update(self, raw_snapshot: str) -> str:
        """Feed a new Live Caption window text snapshot and return the full stitched note."""
        snap = " ".join((raw_snapshot or "").strip().split())
        if not snap or snap == self._active_snapshot:
            return self.get_text()

        if not self._active_snapshot:
            self._active_snapshot = snap
            return self.get_text()

        old_words = self._active_snapshot.split()
        new_words = snap.split()
        old_norm = [_norm_word(w) for w in old_words]
        new_norm = [_norm_word(w) for w in new_words]

        # Case 1: Normal growth or trailing revision (same opening words)
        prefix_check = min(3, len(old_norm), len(new_norm))
        if prefix_check > 0 and old_norm[:prefix_check] == new_norm[:prefix_check]:
            self._active_snapshot = snap
            return self.get_text()

        # Case 2: Rolling scroll — find where the start of new_words appears in old_words
        anchor_len = min(4, len(new_norm))
        match_idx = -1
        if anchor_len >= 2:
            target = new_norm[:anchor_len]
            for i in range(1, len(old_norm) - anchor_len + 1):
                if old_norm[i : i + anchor_len] == target:
                    match_idx = i
                    break

        # Fallback: check suffix/prefix overlap down to 2 words
        if match_idx == -1:
            max_k = min(len(old_norm), len(new_norm))
            for k in range(max_k, 1, -1):
                if old_norm[-k:] == new_norm[:k]:
                    match_idx = len(old_norm) - k
                    break

        if match_idx > 0:
            scrolled_off = " ".join(old_words[:match_idx]).strip()
            if scrolled_off:
                self._committed_parts.append(scrolled_off)
            self._active_snapshot = snap
            return self.get_text()

        # Case 3: No overlap (new video or Live Caption cleared after long pause) -> new paragraph
        if self._active_snapshot:
            self._committed_parts.append(self._active_snapshot + "\n\n")
        self._active_snapshot = snap
        return self.get_text()

    def get_text(self) -> str:
        parts: list[str] = []
        for p in self._committed_parts:
            if p.endswith("\n\n"):
                parts.append(p)
            else:
                parts.append(p + " ")
        if self._active_snapshot:
            parts.append(self._active_snapshot)
        combined = "".join(parts)
        # Clean up spaces right before/after explicit paragraph breaks
        combined = re.sub(r"[ \t]*\n\n[ \t]*", "\n\n", combined)
        return combined.strip()

    def get_formatted_note(self) -> str:
        return format_plain_note_paragraphs(self.get_text())


_LIVE_CAPTION_PS_SCRIPT = r"""
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Get-CaptionElement {
    $root = [System.Windows.Automation.AutomationElement]::RootElement
    $wins = $root.FindAll([System.Windows.Automation.TreeScope]::Children, [System.Windows.Automation.Condition]::TrueCondition)
    foreach ($w in $wins) {
        try {
            $name = $w.Current.Name
            $cls = $w.Current.ClassName
        } catch { continue }

        # Chrome / Edge / Brave built-in Live Caption
        if ($name -eq "Live Caption" -and $cls -like "Chrome_WidgetWin*") {
            $docCond = New-Object System.Windows.Automation.PropertyCondition(
                [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
                [System.Windows.Automation.ControlType]::Document
            )
            $doc = $w.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $docCond)
            if ($doc -ne $null) { return @{ Element = $doc; Source = "chrome" } }
        }

        # Windows 11 native Live Captions
        if ($name -eq "Live captions" -or $cls -eq "LiveCaptionsDesktopWindow") {
            $txtCond = New-Object System.Windows.Automation.PropertyCondition(
                [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
                [System.Windows.Automation.ControlType]::Text
            )
            $txts = $w.FindAll([System.Windows.Automation.TreeScope]::Descendants, $txtCond)
            if ($txts.Count -gt 0) { return @{ Element = $w; Source = "windows" } }
        }
    }
    return $null
}

$cached = $null
$lastText = ""
$reportedWaiting = $false

while ($true) {
    $text = ""
    if ($cached -eq $null) {
        $cached = Get-CaptionElement
        if ($cached -eq $null) {
            if (-not $reportedWaiting) {
                $msg = @{ status = "waiting" } | ConvertTo-Json -Compress
                Write-Output $msg
                $reportedWaiting = $true
            }
            Start-Sleep -Milliseconds 600
            continue
        }
        $reportedWaiting = $false
    }

    try {
        if ($cached.Source -eq "chrome") {
            $text = $cached.Element.Current.Name
        } else {
            $txtCond = New-Object System.Windows.Automation.PropertyCondition(
                [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
                [System.Windows.Automation.ControlType]::Text
            )
            $txts = $cached.Element.FindAll([System.Windows.Automation.TreeScope]::Descendants, $txtCond)
            $parts = @()
            foreach ($t in $txts) {
                $n = $t.Current.Name
                if ($n -and $n -ne "Ready to caption") { $parts += $n }
            }
            $text = ($parts -join " ").Trim()
        }
    } catch {
        $cached = $null
        Start-Sleep -Milliseconds 400
        continue
    }

    if ($text -and $text -ne $lastText) {
        $lastText = $text
        $payload = @{ status = "ok"; source = $cached.Source; text = $text } | ConvertTo-Json -Compress
        Write-Output $payload
    }
    Start-Sleep -Milliseconds 350
}
"""


def capture_live_captions_loop(
    *,
    stop_event: threading.Event,
    on_text: Callable[[str, str], None],
    on_status: Callable[[str], None] | None = None,
    on_error: Callable[[str], None] | None = None,
) -> LiveCaptionStitcher:
    """Read Chrome/Edge or Windows 11 built-in Live Caption text in real time via UI Automation."""
    if sys.platform != "win32":
        msg = "Built-in Live Caption capture is only supported on Windows."
        if on_error:
            on_error(msg)
        raise RuntimeError(msg)

    stitcher = LiveCaptionStitcher()
    proc: subprocess.Popen[str] | None = None

    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                _LIVE_CAPTION_PS_SCRIPT,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creationflags,
        )
        assert proc.stdout is not None

        def _watcher() -> None:
            stop_event.wait()
            if proc and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass

        watcher = threading.Thread(target=_watcher, daemon=True)
        watcher.start()

        for line in proc.stdout:
            if stop_event.is_set():
                break
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue

            status = msg.get("status")
            if status == "waiting":
                if on_status:
                    on_status("Waiting for Chrome or Windows Live Caption window...")
                continue
            if status == "ok":
                raw = msg.get("text") or ""
                full_text = stitcher.update(raw)
                if full_text:
                    on_text(raw, full_text)
    except Exception as exc:
        if on_error and not stop_event.is_set():
            on_error(f"Live Caption capture error: {exc}")
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()

    return stitcher
