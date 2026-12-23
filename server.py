"""FastAPI web dashboard and WebSocket server for StreamScribe."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from capture import (
    capture_live_captions_loop,
    capture_stream_url_loop,
    capture_system_audio_loop,
    normalize_stream_url,
    resolve_live_stream,
)
from refiner import refine_note_text, resolve_api_key
from storage import (
    TranscriptStore,
    count_words,
    export_jsonl,
    export_markdown,
    export_txt,
)
from transcriber import (
    DEFAULT_LANGUAGE,
    SAMPLE_RATE,
    LocalWhisperTranscriber,
    SessionAudioBuffer,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "data"

load_dotenv(BASE_DIR / ".env")

app = FastAPI(title="StreamScribe", version="2.1.0")
store = TranscriptStore(data_dir=DATA_DIR)
transcriber = LocalWhisperTranscriber()


class CaptureStartRequest(BaseModel):
    source_type: str = Field(..., pattern="^(live_caption|system_audio|stream_url)$")
    source_url: str = ""
    platform: str = "tiktok"
    creator: str = ""
    title: str = ""
    model: str = "base"
    language: str | None = DEFAULT_LANGUAGE
    chunk_seconds: float = Field(default=5.0, ge=2.0, le=30.0)
    output_file: str | None = None
    auto_refine: bool = True
    ai_provider: str = Field(default="gemini", pattern="^(gemini|openai|local)$")
    ai_api_key: str | None = None


class RefineRequest(BaseModel):
    text: str
    provider: str = Field(default="gemini", pattern="^(gemini|openai|local)$")
    api_key: str | None = None
    model: str | None = None


class NoteUpdateRequest(BaseModel):
    text: str
    refined: bool | None = None
    title: str | None = None
    creator: str | None = None


class CaptureManager:
    """Manages a single active backend capture (system audio or live stream URL) and WebSocket broadcasts."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._active_info: dict[str, Any] | None = None
        self._event_clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def register_client(self, ws: WebSocket) -> None:
        self._event_clients.add(ws)

    def unregister_client(self, ws: WebSocket) -> None:
        self._event_clients.discard(ws)

    def broadcast_threadsafe(self, payload: dict[str, Any]) -> None:
        if not self._loop or not self._event_clients:
            return
        asyncio.run_coroutine_threadsafe(self._broadcast(payload), self._loop)

    async def _broadcast(self, payload: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        for ws in list(self._event_clients):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._event_clients.discard(ws)

    def start(self, req: CaptureStartRequest) -> dict[str, Any]:
        # Gracefully stop any stale running capture (e.g. after a browser refresh)
        old_thread: threading.Thread | None = None
        with self._lock:
            if self.is_running:
                if self._stop_event:
                    self._stop_event.set()
                old_thread = self._thread
        if old_thread and old_thread.is_alive():
            old_thread.join(timeout=4.0)

        with self._lock:
            if self.is_running:
                raise HTTPException(status_code=409, detail="Previous capture is still stopping. Try again in a moment.")

            creator = req.creator
            title = req.title
            platform = req.platform or "tiktok"
            source_url = req.source_url
            language = req.language if req.language is not None else DEFAULT_LANGUAGE
            stream_meta = None

            if req.source_type == "stream_url":
                try:
                    source_url = normalize_stream_url(req.source_url)
                    stream_meta = resolve_live_stream(source_url)
                except Exception as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                creator = creator or stream_meta.creator
                title = title or stream_meta.title
                if not req.platform:
                    platform = stream_meta.platform

            note, out_path = store.create_note(
                platform=platform,
                source_type=req.source_type,
                creator=creator,
                title=title,
                source_url=source_url,
                model="live_caption" if req.source_type == "live_caption" else req.model,
                language=language,
                output_file=req.output_file,
            )

            stop_event = threading.Event()
            session_audio = SessionAudioBuffer()
            self._stop_event = stop_event
            self._active_info = {
                "note_id": note["id"],
                "output_file": str(out_path.relative_to(BASE_DIR)) if out_path.is_relative_to(BASE_DIR) else str(out_path),
                "platform": note["platform"],
                "source_type": req.source_type,
            }

            def handle_chunk(audio_f32: np.ndarray, offset: float, duration: float) -> None:
                session_audio.append(audio_f32)
                try:
                    result = transcriber.transcribe_chunk(
                        audio_f32,
                        model_size=req.model,
                        language=language,
                    )
                    if result is None:
                        return
                    updated = store.append_draft_text(
                        path=out_path,
                        note_id=note["id"],
                        text=result.text,
                        duration_seconds=session_audio.duration_seconds,
                        language=result.language,
                        platform=note["platform"],
                    )
                    if updated:
                        self.broadcast_threadsafe(
                            {
                                "type": "preview",
                                "text": result.text,
                                "draft_note": updated["note"],
                                "offset_seconds": round(offset, 2),
                                "language": result.language,
                            }
                        )
                except Exception as exc:
                    self.broadcast_threadsafe({"type": "error", "message": f"Transcription error: {exc}"})

            def handle_error(msg: str) -> None:
                self.broadcast_threadsafe({"type": "error", "message": msg})

            def _maybe_auto_refine(raw_text: str | None) -> tuple[str | None, bool]:
                if not raw_text or not raw_text.strip() or not req.auto_refine:
                    return raw_text, False
                provider = req.ai_provider or "gemini"
                if provider != "local" and not resolve_api_key(provider, req.ai_api_key):
                    # Fall back to offline rule-based cleanup if no API key is configured
                    res = refine_note_text(raw_text, provider="local")
                    return res.refined_text, True
                self.broadcast_threadsafe({"type": "refining", "note_id": note["id"], "provider": provider})
                try:
                    res = refine_note_text(raw_text, provider=provider, api_key=req.ai_api_key)
                    return res.refined_text, True
                except Exception as exc:
                    self.broadcast_threadsafe({"type": "error", "message": f"Auto-refine skipped ({exc}); saved unrefined note."})
                    return raw_text, False

            def worker() -> None:
                if req.source_type == "live_caption":
                    started_at = time.monotonic()
                    stitcher = None

                    def handle_caption_text(_raw: str, full_text: str) -> None:
                        dur = time.monotonic() - started_at
                        updated = store.update_draft_text(
                            path=out_path,
                            note_id=note["id"],
                            full_text=full_text,
                            duration_seconds=dur,
                            language=language,
                            platform=note["platform"],
                        )
                        if updated:
                            self.broadcast_threadsafe(
                                {
                                    "type": "preview",
                                    "draft_note": updated["note"],
                                    "word_count": updated["word_count"],
                                    "language": language,
                                }
                            )

                    def handle_caption_status(msg: str) -> None:
                        self.broadcast_threadsafe({"type": "status", "message": msg})

                    try:
                        stitcher = capture_live_captions_loop(
                            stop_event=stop_event,
                            on_text=handle_caption_text,
                            on_status=handle_caption_status,
                            on_error=handle_error,
                        )
                    finally:
                        raw_final = stitcher.get_formatted_note() if stitcher else None
                        final_text, was_refined = _maybe_auto_refine(raw_final)
                        total_dur = time.monotonic() - started_at
                        saved = store.finalize_note(
                            path=out_path,
                            note_id=note["id"],
                            full_text=final_text,
                            duration_seconds=total_dur,
                            language=language,
                            refined=was_refined,
                            platform=note["platform"],
                        )
                        if saved:
                            self.broadcast_threadsafe({"type": "finalized", "note": saved})
                        self.broadcast_threadsafe({"type": "stopped", "note_id": note["id"]})
                    return

                try:
                    if req.source_type == "system_audio":
                        capture_system_audio_loop(
                            chunk_seconds=req.chunk_seconds,
                            stop_event=stop_event,
                            on_chunk=handle_chunk,
                            on_error=handle_error,
                        )
                    else:
                        assert stream_meta is not None
                        capture_stream_url_loop(
                            meta=stream_meta,
                            chunk_seconds=req.chunk_seconds,
                            stop_event=stop_event,
                            on_chunk=handle_chunk,
                            on_error=handle_error,
                        )
                finally:
                    self.broadcast_threadsafe({"type": "finalizing", "note_id": note["id"]})
                    final_text: str | None = None
                    final_lang: str | None = None
                    total_dur = session_audio.duration_seconds
                    try:
                        full_audio = session_audio.read_all()
                        if full_audio.size >= SAMPLE_RATE // 2:
                            full_res = transcriber.transcribe_full_audio(
                                full_audio,
                                model_size=req.model,
                                language=language,
                            )
                            if full_res is not None:
                                final_text = full_res.text
                                final_lang = full_res.language
                                total_dur = full_res.duration_seconds
                    except Exception as exc:
                        self.broadcast_threadsafe({"type": "error", "message": f"Finalization error: {exc}"})
                    finally:
                        session_audio.cleanup()

                    final_text, was_refined = _maybe_auto_refine(final_text)
                    saved = store.finalize_note(
                        path=out_path,
                        note_id=note["id"],
                        full_text=final_text,
                        duration_seconds=total_dur,
                        language=final_lang,
                        refined=was_refined,
                        platform=note["platform"],
                    )
                    if saved:
                        self.broadcast_threadsafe({"type": "finalized", "note": saved})
                    self.broadcast_threadsafe({"type": "stopped", "note_id": note["id"]})

            self._thread = threading.Thread(target=worker, name="live-capture-worker", daemon=True)
            self._thread.start()
            return dict(self._active_info)

    def stop(self) -> dict[str, Any]:
        with self._lock:
            if self._stop_event:
                self._stop_event.set()
            running = self.is_running
        return {"status": "finalizing" if running else "stopped"}

    def status(self) -> dict[str, Any]:
        return {
            "running": self.is_running,
            "active": self._active_info if self.is_running else None,
        }


manager = CaptureManager()


@app.on_event("startup")
async def _on_startup() -> None:
    manager.set_loop(asyncio.get_running_loop())


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/status")
async def get_status() -> dict[str, Any]:
    return manager.status()


@app.post("/api/capture/start")
async def start_capture(req: CaptureStartRequest) -> dict[str, Any]:
    return manager.start(req)


@app.post("/api/capture/stop")
async def stop_capture() -> dict[str, Any]:
    return manager.stop()


def _safe_data_file(filename: str) -> Path:
    if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".json"):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    path = (DATA_DIR / filename).resolve()
    if path.parent != DATA_DIR.resolve() or not path.exists():
        raise HTTPException(status_code=404, detail="File not found.")
    return path


@app.get("/api/files")
async def list_files() -> dict[str, Any]:
    return {"files": store.list_files()}


@app.get("/api/files/{filename}")
async def get_file_json(filename: str) -> JSONResponse:
    path = _safe_data_file(filename)
    return JSONResponse(store.read_file(path, path.stem.replace("user_data_", "")))


@app.get("/api/files/{filename}/download")
async def download_file(filename: str) -> FileResponse:
    path = _safe_data_file(filename)
    return FileResponse(path, media_type="application/json", filename=path.name)


@app.get("/api/refine/config")
async def refine_config() -> dict[str, Any]:
    return {
        "has_gemini_env": bool(resolve_api_key("gemini")),
        "has_openai_env": bool(resolve_api_key("openai")),
    }


@app.post("/api/refine")
async def refine_note_endpoint(req: RefineRequest) -> dict[str, Any]:
    try:
        res = await asyncio.to_thread(
            refine_note_text,
            req.text,
            provider=req.provider,
            api_key=req.api_key,
            model=req.model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {
        "refined_text": res.refined_text,
        "word_count": count_words(res.refined_text),
        "provider": res.provider,
        "model": res.model,
    }


@app.put("/api/files/{filename}/notes/{note_id}")
async def update_note_endpoint(filename: str, note_id: str, req: NoteUpdateRequest) -> dict[str, Any]:
    path = _safe_data_file(filename)
    platform = path.stem.replace("user_data_", "")
    saved = store.save_edited_note(
        path=path,
        note_id=note_id,
        text=req.text,
        refined=req.refined,
        title=req.title,
        creator=req.creator,
        platform=platform,
    )
    if saved is None:
        raise HTTPException(status_code=404, detail="Note not found.")
    return {"note": saved}


@app.get("/api/files/{filename}/export")
async def export_file(
    filename: str,
    format: str = Query(default="jsonl", pattern="^(jsonl|md|txt)$"),
) -> Response:
    path = _safe_data_file(filename)
    data = store.read_file(path, path.stem.replace("user_data_", ""))
    stem = path.stem

    if format == "jsonl":
        content = export_jsonl(data)
        media_type = "application/x-ndjson; charset=utf-8"
        out_name = f"{stem}.jsonl"
    elif format == "md":
        content = export_markdown(data)
        media_type = "text/markdown; charset=utf-8"
        out_name = f"{stem}.md"
    else:
        content = export_txt(data)
        media_type = "text/plain; charset=utf-8"
        out_name = f"{stem}.txt"

    return Response(
        content=content.encode("utf-8"),
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{out_name}"'},
    )


@app.websocket("/ws/events")
async def ws_events(websocket: WebSocket) -> None:
    await websocket.accept()
    manager.register_client(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        manager.unregister_client(websocket)


@app.websocket("/ws/browser-audio")
async def ws_browser_audio(websocket: WebSocket) -> None:
    await websocket.accept()
    params = websocket.query_params
    platform = params.get("platform") or "tiktok"
    creator = params.get("creator") or ""
    title = params.get("title") or ""
    model = params.get("model") or "base"
    raw_lang = params.get("language")
    language = raw_lang if raw_lang is not None and raw_lang.strip() else DEFAULT_LANGUAGE
    try:
        chunk_seconds = max(2.0, min(30.0, float(params.get("chunk_seconds") or "5")))
    except ValueError:
        chunk_seconds = 5.0

    note, out_path = store.create_note(
        platform=platform,
        source_type="browser_tab",
        creator=creator,
        title=title,
        model=model,
        language=language,
    )

    rel_out = str(out_path.relative_to(BASE_DIR)) if out_path.is_relative_to(BASE_DIR) else str(out_path)
    await websocket.send_json(
        {
            "type": "session_started",
            "note_id": note["id"],
            "output_file": rel_out,
        }
    )

    samples_per_chunk = int(SAMPLE_RATE * chunk_seconds)
    preview_buffer = np.empty(0, dtype=np.float32)
    session_audio = SessionAudioBuffer()
    started_at = time.monotonic()
    finalized = False

    async def process_preview_chunk(chunk: np.ndarray, offset: float) -> None:
        result = await asyncio.to_thread(
            transcriber.transcribe_chunk,
            chunk,
            model_size=model,
            language=language,
        )
        if result is None:
            return
        updated = store.append_draft_text(
            path=out_path,
            note_id=note["id"],
            text=result.text,
            duration_seconds=session_audio.duration_seconds,
            language=result.language,
            platform=note["platform"],
        )
        if updated:
            await websocket.send_json(
                {
                    "type": "preview",
                    "text": result.text,
                    "draft_note": updated["note"],
                    "offset_seconds": round(offset, 2),
                    "language": result.language,
                }
            )

    async def run_finalization(
        send_to_client: bool,
        *,
        auto_refine: bool = False,
        ai_provider: str = "gemini",
        ai_api_key: str | None = None,
    ) -> None:
        nonlocal finalized
        if finalized:
            return
        finalized = True

        if send_to_client:
            try:
                await websocket.send_json({"type": "finalizing", "note_id": note["id"]})
            except Exception:
                send_to_client = False

        final_text: str | None = None
        final_lang: str | None = None
        was_refined = False
        total_dur = session_audio.duration_seconds

        try:
            full_audio = session_audio.read_all()
            if full_audio.size >= SAMPLE_RATE // 2:
                full_res = await asyncio.to_thread(
                    transcriber.transcribe_full_audio,
                    full_audio,
                    model_size=model,
                    language=language,
                )
                if full_res is not None:
                    final_text = full_res.text
                    final_lang = full_res.language
                    total_dur = full_res.duration_seconds
        except Exception as exc:
            if send_to_client:
                try:
                    await websocket.send_json({"type": "error", "message": f"Finalization error: {exc}"})
                except Exception:
                    pass
        finally:
            session_audio.cleanup()

        if auto_refine and final_text and final_text.strip():
            prov = ai_provider or "gemini"
            if prov != "local" and not resolve_api_key(prov, ai_api_key):
                res = await asyncio.to_thread(refine_note_text, final_text, provider="local")
                final_text = res.refined_text
                was_refined = True
            else:
                if send_to_client:
                    try:
                        await websocket.send_json({"type": "refining", "note_id": note["id"], "provider": prov})
                    except Exception:
                        pass
                try:
                    res = await asyncio.to_thread(
                        refine_note_text,
                        final_text,
                        provider=prov,
                        api_key=ai_api_key,
                    )
                    final_text = res.refined_text
                    was_refined = True
                except Exception as exc:
                    if send_to_client:
                        try:
                            await websocket.send_json(
                                {"type": "error", "message": f"Auto-refine skipped ({exc}); saved unrefined note."}
                            )
                        except Exception:
                            pass

        saved = store.finalize_note(
            path=out_path,
            note_id=note["id"],
            full_text=final_text,
            duration_seconds=total_dur,
            language=final_lang,
            refined=was_refined,
            platform=note["platform"],
        )
        if send_to_client and saved:
            try:
                await websocket.send_json({"type": "finalized", "note": saved})
            except Exception:
                pass

    try:
        while True:
            msg = await websocket.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if msg.get("text"):
                try:
                    payload = json.loads(msg["text"])
                except json.JSONDecodeError:
                    payload = {}
                if payload.get("type") == "stop":
                    await run_finalization(
                        send_to_client=True,
                        auto_refine=bool(payload.get("auto_refine", True)),
                        ai_provider=str(payload.get("ai_provider") or "gemini"),
                        ai_api_key=payload.get("ai_api_key"),
                    )
                    await websocket.close()
                    return
                continue

            data = msg.get("bytes")
            if not data:
                continue

            incoming = np.frombuffer(data, dtype=np.float32)
            session_audio.append(incoming)
            preview_buffer = np.concatenate((preview_buffer, incoming))

            while preview_buffer.size >= samples_per_chunk:
                chunk = preview_buffer[:samples_per_chunk].copy()
                preview_buffer = preview_buffer[samples_per_chunk:]
                offset = max(0.0, (time.monotonic() - started_at) - chunk_seconds)
                await process_preview_chunk(chunk, offset)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass
    finally:
        await run_finalization(send_to_client=False)
