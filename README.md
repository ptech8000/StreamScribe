# Live Video Transcriber

Capture audio from live videos (TikTok Live, YouTube Live, Twitch, Instagram, or any browser tab / system audio), transcribe locally and offline with **faster-whisper**, and save structured transcripts to `data/user_data_<platform>.json` (default: `data/user_data_tiktok.json`).

## Features

- **3 Capture Modes**:
  1. **Browser Tab Audio** (Web Dashboard) — Captures audio directly from your browser tab (`getDisplayMedia`) with zero OS audio setup and no platform anti-bot blocks.
  2. **Windows System Audio (WASAPI Loopback)** — Captures whatever is playing through your speakers/headphones.
  3. **Direct Live Stream URL / `@username`** — Resolves live streams via `yt-dlp` and pipes audio via bundled `ffmpeg` (`imageio-ffmpeg`).
- **100% Local Offline Transcription** — Uses `faster-whisper` with Silero VAD filtering and silence gating (auto-uses CUDA GPU if available, otherwise CPU `int8`).
- **Crash-Safe JSON Storage** — Every transcribed segment is atomically flushed to `data/user_data_tiktok.json` (or `data/user_data_<platform>.json`).
- **Web Dashboard + CLI** — Use the browser UI to monitor live captions and view/download JSON files, or run directly from the terminal.

## Quick Start

```powershell
# Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 1. Start the local web dashboard (recommended)
python cli.py web
# Open http://127.0.0.1:8765 in Chrome or Edge
```

### CLI Examples

```powershell
# Capture Windows system audio while watching TikTok Live
python cli.py system --platform tiktok --creator @username --model base

# Capture a TikTok Live stream URL or @username directly
python cli.py stream @username --platform tiktok --model base
python cli.py stream "https://www.tiktok.com/@username/live" --model small --language en

# List saved transcript JSON files
python cli.py list
```

## Output JSON Format (`data/user_data_tiktok.json`)

```json
{
  "platform": "tiktok",
  "created_at": "2026-12-23T13:05:00+00:00",
  "updated_at": "2026-12-23T13:10:00+00:00",
  "total_sessions": 1,
  "total_segments": 2,
  "sessions": [
    {
      "session_id": "20261223_130500_ab12cd",
      "platform": "tiktok",
      "creator": "@username",
      "title": "Evening live Q&A",
      "source_type": "browser_tab",
      "source_url": "",
      "started_at": "2026-12-23T13:05:00+00:00",
      "ended_at": "2026-12-23T13:10:00+00:00",
      "model": "base",
      "language": "en",
      "full_transcript": "Hello everyone welcome to the live! Thanks for joining.",
      "segments": [
        {
          "id": 1,
          "timestamp": "2026-12-23T13:05:05+00:00",
          "offset_seconds": 0.0,
          "duration_seconds": 5.0,
          "text": "Hello everyone welcome to the live!",
          "language": "en",
          "confidence": 0.942
        }
      ]
    }
  ]
}
```
