# StreamScribe

Capture audio from live videos (TikTok Live, YouTube Live, Twitch, Instagram, or any browser tab / system audio), transcribe locally and offline with **faster-whisper**, and save clean, full-note transcripts ready for model training to `data/user_data_<platform>.json` (default: `data/user_data_tiktok.json`).

## Features

- **4 Capture Modes**:
  1. **Built-in Live Caption** (Default, Windows) — Reads text directly from your laptop's **Chrome / Edge Live Caption** or **Windows 11 Live Captions** window in real time via Windows UI Automation, stitching rolling captions into one unbroken note with zero Whisper CPU load.
  2. **Browser Tab Audio** (Web Dashboard) — Captures audio directly from your browser tab (`getDisplayMedia`) with zero OS audio setup and no platform anti-bot blocks.
  3. **Windows System Audio (WASAPI Loopback)** — Captures whatever is playing through your speakers/headphones.
  4. **Direct Live Stream URL / `@username`** — Resolves live streams via `yt-dlp` and pipes audio via bundled `ffmpeg` (`imageio-ffmpeg`).
- **Live Preview + Full-Audio Finalization** — Shows live captions while recording, then automatically re-transcribes the complete uninterrupted audio on Stop (`beam_size=5`, `condition_on_previous_text=True`) to produce clean, unbroken sentences grouped into natural paragraphs.
- **English Default (Configurable)** — Defaults to English (`en`) to prevent Whisper from misdetecting accents as other languages; switch to `auto` or another language anytime.
- **Clean Note JSON + Training Exports** — Saves clean full-note JSON (no noisy 5-second chopped segments) with one-click export to **JSONL** (training-ready), **Markdown (`.md`)**, and **Plain Text (`.txt`)**.
- **AI Note Refiner & Editor** — Click **✨ Refine with AI** in the dashboard (supports **Gemini**, **OpenAI**, or **Offline Rule-Based Cleanup**) to cross-check misheard words from context, remove stray/duplicate words, and manually edit before clicking **Save Note**. Set `GEMINI_API_KEY` or `OPENAI_API_KEY` in `.env` or paste your key in **AI Settings**.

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
# Capture directly from Chrome / Windows built-in Live Caption (fastest & cleanest)
python cli.py captions --platform tiktok --creator @username

# Capture Windows system audio while watching TikTok Live
python cli.py system --platform tiktok --creator @username --model base

# Capture a TikTok Live stream URL or @username directly
python cli.py stream @username --platform tiktok --model base
python cli.py stream "https://www.tiktok.com/@username/live" --model small --language en

# List saved note JSON files
python cli.py list

# Export saved notes to training-ready JSONL, Markdown, or TXT
python cli.py export user_data_tiktok.json --format jsonl
python cli.py export user_data_tiktok.json --format md
python cli.py export user_data_tiktok.json --format txt
```

## Output JSON Format (`data/user_data_tiktok.json`)

```json
{
  "platform": "tiktok",
  "created_at": "2026-12-23T13:05:00+00:00",
  "updated_at": "2026-12-23T13:10:00+00:00",
  "total_notes": 1,
  "total_words": 24,
  "notes": [
    {
      "id": "20261223_130500_ab12cd",
      "platform": "tiktok",
      "creator": "@username",
      "title": "Evening live Q&A",
      "source_type": "browser_tab",
      "source_url": "",
      "date": "2026-12-23T13:05:00+00:00",
      "ended_at": "2026-12-23T13:10:00+00:00",
      "duration_seconds": 125.4,
      "language": "en",
      "model": "base",
      "word_count": 24,
      "status": "finalized",
      "note": "Hello everyone, welcome to the live session.\n\nToday we are talking about building clean datasets for model training."
    }
  ]
}
```
