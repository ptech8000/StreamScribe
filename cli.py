"""Command-line interface for Live Video Transcriber."""

from __future__ import annotations

import argparse
import signal
import sys
import threading
from pathlib import Path

import numpy as np

from capture import (
    capture_stream_url_loop,
    capture_system_audio_loop,
    normalize_stream_url,
    resolve_live_stream,
)
from storage import TranscriptStore
from transcriber import LocalWhisperTranscriber

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


def _run_capture_cli(
    *,
    source_type: str,
    platform: str,
    creator: str,
    title: str,
    source_url: str,
    model: str,
    language: str | None,
    chunk_seconds: float,
    output_file: str | None,
) -> int:
    store = TranscriptStore(data_dir=DATA_DIR)
    transcriber = LocalWhisperTranscriber()

    stream_meta = None
    if source_type == "stream_url":
        url = normalize_stream_url(source_url)
        print(f"Resolving live stream: {url} ...")
        try:
            stream_meta = resolve_live_stream(url)
        except Exception as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 1
        source_url = url
        creator = creator or stream_meta.creator
        title = title or stream_meta.title
        if not platform:
            platform = stream_meta.platform

    session, out_path = store.create_session(
        platform=platform or "tiktok",
        source_type=source_type,
        creator=creator,
        title=title,
        source_url=source_url,
        model=model,
        language=language,
        output_file=output_file,
    )

    print(f"Session started : {session['session_id']}")
    print(f"Saving JSON to  : {out_path}")
    print(f"Whisper model   : {model} (language={language or 'auto'}, chunk={chunk_seconds}s)")
    print("Press Ctrl+C to stop capturing.\n")

    stop_event = threading.Event()

    def _handle_sigint(_signum: int, _frame: object) -> None:
        if not stop_event.is_set():
            print("\nStopping capture and saving session...")
            stop_event.set()

    signal.signal(signal.SIGINT, _handle_sigint)

    def on_chunk(audio_f32: np.ndarray, offset: float, duration: float) -> None:
        result = transcriber.transcribe_chunk(
            audio_f32,
            model_size=model,
            language=language,
        )
        if result is None:
            return
        seg = store.append_segment(
            path=out_path,
            session_id=session["session_id"],
            text=result.text,
            offset_seconds=offset,
            duration_seconds=duration,
            language=result.language,
            confidence=result.confidence,
            platform=session["platform"],
        )
        if seg:
            mins = int(seg["offset_seconds"] // 60)
            secs = int(seg["offset_seconds"] % 60)
            print(f"[{mins:02d}:{secs:02d}] ({seg['language']}) {seg['text']}", flush=True)

    def on_error(msg: str) -> None:
        print(f"[ERROR] {msg}", file=sys.stderr)

    try:
        if source_type == "system_audio":
            capture_system_audio_loop(
                chunk_seconds=chunk_seconds,
                stop_event=stop_event,
                on_chunk=on_chunk,
                on_error=on_error,
            )
        else:
            assert stream_meta is not None
            capture_stream_url_loop(
                meta=stream_meta,
                chunk_seconds=chunk_seconds,
                stop_event=stop_event,
                on_chunk=on_chunk,
                on_error=on_error,
            )
    finally:
        store.end_session(path=out_path, session_id=session["session_id"], platform=session["platform"])
        print(f"Saved transcript to {out_path}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="live-transcriber",
        description="Capture live video audio (TikTok, YouTube, system audio), transcribe locally with Whisper, and save to user_data_<platform>.json.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # web
    p_web = sub.add_parser("web", help="Launch the local web dashboard")
    p_web.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    p_web.add_argument("--port", type=int, default=8765, help="Port to listen on (default: 8765)")

    # system
    p_sys = sub.add_parser("system", help="Capture Windows system audio (WASAPI loopback)")
    p_sys.add_argument("--platform", default="tiktok", help="Platform label -> user_data_<platform>.json (default: tiktok)")
    p_sys.add_argument("--creator", default="", help="Creator handle (e.g. @username)")
    p_sys.add_argument("--title", default="", help="Optional session title")
    p_sys.add_argument("--output", default=None, help="Custom output JSON filename/path")
    p_sys.add_argument("--model", default="base", choices=["tiny", "base", "small", "medium", "large-v3"], help="Whisper model size")
    p_sys.add_argument("--language", default=None, help="Language code (e.g. en, es) or omit for auto-detect")
    p_sys.add_argument("--chunk", type=float, default=5.0, help="Seconds per transcription chunk (default: 5)")

    # stream
    p_stream = sub.add_parser("stream", help="Capture a live stream URL or TikTok @username directly")
    p_stream.add_argument("url", help="TikTok Live URL, @username, or any yt-dlp supported live stream URL")
    p_stream.add_argument("--platform", default="tiktok", help="Platform label -> user_data_<platform>.json (default: tiktok)")
    p_stream.add_argument("--creator", default="", help="Creator handle override")
    p_stream.add_argument("--title", default="", help="Optional session title override")
    p_stream.add_argument("--output", default=None, help="Custom output JSON filename/path")
    p_stream.add_argument("--model", default="base", choices=["tiny", "base", "small", "medium", "large-v3"], help="Whisper model size")
    p_stream.add_argument("--language", default=None, help="Language code (e.g. en, es) or omit for auto-detect")
    p_stream.add_argument("--chunk", type=float, default=5.0, help="Seconds per transcription chunk (default: 5)")

    # list
    sub.add_parser("list", help="List saved transcript JSON files")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "web":
        import uvicorn

        print(f"Starting Live Video Transcriber dashboard at http://{args.host}:{args.port}")
        uvicorn.run("server:app", host=args.host, port=args.port, reload=False)
        return 0

    if args.command == "system":
        return _run_capture_cli(
            source_type="system_audio",
            platform=args.platform,
            creator=args.creator,
            title=args.title,
            source_url="",
            model=args.model,
            language=args.language,
            chunk_seconds=args.chunk,
            output_file=args.output,
        )

    if args.command == "stream":
        return _run_capture_cli(
            source_type="stream_url",
            platform=args.platform,
            creator=args.creator,
            title=args.title,
            source_url=args.url,
            model=args.model,
            language=args.language,
            chunk_seconds=args.chunk,
            output_file=args.output,
        )

    if args.command == "list":
        store = TranscriptStore(data_dir=DATA_DIR)
        files = store.list_files()
        if not files:
            print("No transcript JSON files saved yet.")
            return 0
        for f in files:
            print(f"{f['filename']}  |  sessions={f['total_sessions']}  segments={f['total_segments']}  ({f['size_bytes']} bytes)")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
