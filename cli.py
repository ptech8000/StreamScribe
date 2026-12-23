"""Command-line interface for StreamScribe."""

from __future__ import annotations

import argparse
import signal
import sys
import threading
from pathlib import Path

import numpy as np

from capture import (
    capture_live_captions_loop,
    capture_stream_url_loop,
    capture_system_audio_loop,
    normalize_stream_url,
    resolve_live_stream,
)
from storage import TranscriptStore, export_jsonl, export_markdown, export_txt
from transcriber import (
    DEFAULT_LANGUAGE,
    SAMPLE_RATE,
    LocalWhisperTranscriber,
    SessionAudioBuffer,
)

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
    language: str,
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

    note, out_path = store.create_note(
        platform=platform or "tiktok",
        source_type=source_type,
        creator=creator,
        title=title,
        source_url=source_url,
        model=model,
        language=language,
        output_file=output_file,
    )

    print(f"Note started    : {note['id']}")
    print(f"Saving JSON to  : {out_path}")
    print(f"Whisper model   : {model} (language={language}, preview_chunk={chunk_seconds}s)")
    print("Press Ctrl+C to stop and finalize the full clean note.\n")

    stop_event = threading.Event()
    session_audio = SessionAudioBuffer()

    def _handle_sigint(_signum: int, _frame: object) -> None:
        if not stop_event.is_set():
            print("\nStopping capture and finalizing full note from complete audio...")
            stop_event.set()

    signal.signal(signal.SIGINT, _handle_sigint)

    def on_chunk(audio_f32: np.ndarray, offset: float, _duration: float) -> None:
        session_audio.append(audio_f32)
        result = transcriber.transcribe_chunk(
            audio_f32,
            model_size=model,
            language=language,
        )
        if result is None:
            return
        store.append_draft_text(
            path=out_path,
            note_id=note["id"],
            text=result.text,
            duration_seconds=session_audio.duration_seconds,
            language=result.language,
            platform=note["platform"],
        )
        mins = int(offset // 60)
        secs = int(offset % 60)
        print(f"[preview {mins:02d}:{secs:02d}] {result.text}", flush=True)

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
        final_text: str | None = None
        final_lang: str | None = None
        total_dur = session_audio.duration_seconds
        try:
            full_audio = session_audio.read_all()
            if full_audio.size >= SAMPLE_RATE // 2:
                full_res = transcriber.transcribe_full_audio(
                    full_audio,
                    model_size=model,
                    language=language,
                )
                if full_res is not None:
                    final_text = full_res.text
                    final_lang = full_res.language
                    total_dur = full_res.duration_seconds
        finally:
            session_audio.cleanup()

        saved = store.finalize_note(
            path=out_path,
            note_id=note["id"],
            full_text=final_text,
            duration_seconds=total_dur,
            language=final_lang,
            platform=note["platform"],
        )
        print(f"\nSaved finalized note ({saved['word_count'] if saved else 0} words) to {out_path}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="streamscribe",
        description="Capture live video audio (TikTok, YouTube, system audio), transcribe locally with Whisper into clean notes, and export for model training.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # web
    p_web = sub.add_parser("web", help="Launch the local web dashboard")
    p_web.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    p_web.add_argument("--port", type=int, default=8765, help="Port to listen on (default: 8765)")

    # captions (built-in Chrome / Windows Live Caption)
    p_cap = sub.add_parser("captions", help="Capture text directly from Chrome or Windows built-in Live Caption")
    p_cap.add_argument("--platform", default="tiktok", help="Platform label -> user_data_<platform>.json (default: tiktok)")
    p_cap.add_argument("--creator", default="", help="Creator handle (e.g. @username)")
    p_cap.add_argument("--title", default="", help="Optional note title")
    p_cap.add_argument("--output", default=None, help="Custom output JSON filename/path")
    p_cap.add_argument("--language", default=DEFAULT_LANGUAGE, help="Language tag (default: en)")

    # system
    p_sys = sub.add_parser("system", help="Capture Windows system audio (WASAPI loopback)")
    p_sys.add_argument("--platform", default="tiktok", help="Platform label -> user_data_<platform>.json (default: tiktok)")
    p_sys.add_argument("--creator", default="", help="Creator handle (e.g. @username)")
    p_sys.add_argument("--title", default="", help="Optional note title")
    p_sys.add_argument("--output", default=None, help="Custom output JSON filename/path")
    p_sys.add_argument("--model", default="base", choices=["tiny", "base", "small", "medium", "large-v3"], help="Whisper model size")
    p_sys.add_argument("--language", default=DEFAULT_LANGUAGE, help="Language code (default: en; use 'auto' for auto-detect)")
    p_sys.add_argument("--chunk", type=float, default=5.0, help="Seconds per live preview chunk (default: 5)")

    # stream
    p_stream = sub.add_parser("stream", help="Capture a live stream URL or TikTok @username directly")
    p_stream.add_argument("url", help="TikTok Live URL, @username, or any yt-dlp supported live stream URL")
    p_stream.add_argument("--platform", default="tiktok", help="Platform label -> user_data_<platform>.json (default: tiktok)")
    p_stream.add_argument("--creator", default="", help="Creator handle override")
    p_stream.add_argument("--title", default="", help="Optional note title override")
    p_stream.add_argument("--output", default=None, help="Custom output JSON filename/path")
    p_stream.add_argument("--model", default="base", choices=["tiny", "base", "small", "medium", "large-v3"], help="Whisper model size")
    p_stream.add_argument("--language", default=DEFAULT_LANGUAGE, help="Language code (default: en; use 'auto' for auto-detect)")
    p_stream.add_argument("--chunk", type=float, default=5.0, help="Seconds per live preview chunk (default: 5)")

    # list
    sub.add_parser("list", help="List saved note JSON files")

    # export
    p_exp = sub.add_parser("export", help="Export a saved note JSON file to jsonl, md, or txt")
    p_exp.add_argument("file", help="Filename in data/ (e.g. user_data_tiktok.json) or full path")
    p_exp.add_argument("--format", default="jsonl", choices=["jsonl", "md", "txt"], help="Export format (default: jsonl)")
    p_exp.add_argument("--out", default=None, help="Output file path (default: same stem with new extension)")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "web":
        import uvicorn

        print(f"Starting StreamScribe dashboard at http://{args.host}:{args.port}")
        uvicorn.run("server:app", host=args.host, port=args.port, reload=False)
        return 0

    if args.command == "captions":
        import time

        store = TranscriptStore(data_dir=DATA_DIR)
        note, out_path = store.create_note(
            platform=args.platform,
            source_type="live_caption",
            creator=args.creator,
            title=args.title,
            model="live_caption",
            language=args.language,
            output_file=args.output,
        )
        print(f"Note started    : {note['id']}")
        print(f"Saving JSON to  : {out_path}")
        print("Listening to Chrome / Windows Live Caption... Press Ctrl+C to stop and save.\n")

        stop_event = threading.Event()
        started_at = time.monotonic()

        def _handle_sigint(_signum: int, _frame: object) -> None:
            if not stop_event.is_set():
                print("\nStopping Live Caption capture and saving formatted note...")
                stop_event.set()

        signal.signal(signal.SIGINT, _handle_sigint)

        def on_text(_raw: str, full_text: str) -> None:
            updated = store.update_draft_text(
                path=out_path,
                note_id=note["id"],
                full_text=full_text,
                duration_seconds=time.monotonic() - started_at,
                language=args.language,
                platform=note["platform"],
            )
            if updated:
                print(f"\rCaptured {updated['word_count']} words...", end="", flush=True)

        stitcher = capture_live_captions_loop(
            stop_event=stop_event,
            on_text=on_text,
            on_status=lambda m: print(f"[INFO] {m}", flush=True),
            on_error=lambda m: print(f"[ERROR] {m}", file=sys.stderr),
        )
        saved = store.finalize_note(
            path=out_path,
            note_id=note["id"],
            full_text=stitcher.get_formatted_note(),
            duration_seconds=time.monotonic() - started_at,
            language=args.language,
            platform=note["platform"],
        )
        print(f"\nSaved finalized note ({saved['word_count'] if saved else 0} words) to {out_path}")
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
            print("No note JSON files saved yet.")
            return 0
        for f in files:
            print(f"{f['filename']}  |  notes={f['total_notes']}  words={f['total_words']}  ({f['size_bytes']} bytes)")
        return 0

    if args.command == "export":
        store = TranscriptStore(data_dir=DATA_DIR)
        src = Path(args.file)
        if not src.exists():
            src = DATA_DIR / args.file
        if not src.exists():
            print(f"[ERROR] File not found: {args.file}", file=sys.stderr)
            return 1
        data = store.read_file(src, src.stem.replace("user_data_", ""))
        if args.format == "jsonl":
            content = export_jsonl(data)
        elif args.format == "md":
            content = export_markdown(data)
        else:
            content = export_txt(data)
        out_path = Path(args.out) if args.out else src.with_suffix(f".{args.format}")
        out_path.write_text(content, encoding="utf-8")
        print(f"Exported {out_path}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
