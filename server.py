"""FastAPI web dashboard and WebSocket server for Live Video Transcriber."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from capture import (
    capture_stream_url_loop,
    capture_system_audio_loop,
    normalize_stream_url,
    resolve_live_stream,
)
from storage import TranscriptStore
from transcriber import SAMPLE_RATE, LocalWhisperTranscriber

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "data"

app = FastAPI(title="Live Video Transcriber", version="1.0.0")
store = TranscriptStore(data_dir=DATA_DIR)
transcriber = LocalWhisperTranscriber()


class CaptureStartRequest(BaseModel):
    source_type: str = Field(..., pattern="^(system_audio|stream_url)$")
    source_url: str = ""
    platform: str = "tiktok"
    creator: str = ""
    title: str = ""
    model: str = "base"
    language: str | None = None
    chunk_seconds: float = Field(default=5.0, ge=2.0, le=30.0)
    output_file: str | None = None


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
        with self._lock:
            if self.is_running:
                raise HTTPException(status_code=409, detail="A capture session is already running. Stop it first.")

            creator = req.creator
            title = req.title
            platform = req.platform or "tiktok"
            source_url = req.source_url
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

            session, out_path = store.create_session(
                platform=platform,
                source_type=req.source_type,
                creator=creator,
                title=title,
                source_url=source_url,
                model=req.model,
                language=req.language,
                output_file=req.output_file,
            )

            stop_event = threading.Event()
            self._stop_event = stop_event
            self._active_info = {
                "session_id": session["session_id"],
                "output_file": str(out_path.relative_to(BASE_DIR)) if out_path.is_relative_to(BASE_DIR) else str(out_path),
                "platform": session["platform"],
                "source_type": req.source_type,
            }

            def handle_chunk(audio_f32: np.ndarray, offset: float, duration: float) -> None:
                try:
                    result = transcriber.transcribe_chunk(
                        audio_f32,
                        model_size=req.model,
                        language=req.language,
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
                        self.broadcast_threadsafe({"type": "segment", "segment": seg})
                except Exception as exc:
                    self.broadcast_threadsafe({"type": "error", "message": f"Transcription error: {exc}"})

            def handle_error(msg: str) -> None:
                self.broadcast_threadsafe({"type": "error", "message": msg})

            def worker() -> None:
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
                    store.end_session(path=out_path, session_id=session["session_id"], platform=session["platform"])
                    self.broadcast_threadsafe({"type": "stopped", "session_id": session["session_id"]})

            self._thread = threading.Thread(target=worker, name="live-capture-worker", daemon=True)
            self._thread.start()
            return dict(self._active_info)

    def stop(self) -> dict[str, Any]:
        with self._lock:
            if self._stop_event:
                self._stop_event.set()
            thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=4.0)
        return {"status": "stopped"}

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
    language = params.get("language") or None
    try:
        chunk_seconds = max(2.0, min(30.0, float(params.get("chunk_seconds") or "5")))
    except ValueError:
        chunk_seconds = 5.0

    session, out_path = store.create_session(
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
            "session_id": session["session_id"],
            "output_file": rel_out,
        }
    )

    samples_per_chunk = int(SAMPLE_RATE * chunk_seconds)
    audio_buffer = np.empty(0, dtype=np.float32)
    started_at = time.monotonic()

    async def process_audio(chunk: np.ndarray, offset: float, duration: float) -> None:
        result = await asyncio.to_thread(
            transcriber.transcribe_chunk,
            chunk,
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
            await websocket.send_json({"type": "segment", "segment": seg})

    try:
        while True:
            data = await websocket.receive_bytes()
            if not data:
                continue
            incoming = np.frombuffer(data, dtype=np.float32)
            audio_buffer = np.concatenate((audio_buffer, incoming))

            while audio_buffer.size >= samples_per_chunk:
                chunk = audio_buffer[:samples_per_chunk].copy()
                audio_buffer = audio_buffer[samples_per_chunk:]
                offset = max(0.0, (time.monotonic() - started_at) - chunk_seconds)
                await process_audio(chunk, offset, chunk_seconds)
    except WebSocketDisconnect:
        # Flush remaining audio (>= 1 second) on disconnect
        if audio_buffer.size >= SAMPLE_RATE:
            try:
                duration = audio_buffer.size / SAMPLE_RATE
                offset = max(0.0, (time.monotonic() - started_at) - duration)
                result = await asyncio.to_thread(
                    transcriber.transcribe_chunk,
                    audio_buffer,
                    model_size=model,
                    language=language,
                )
                if result is not None:
                    store.append_segment(
                        path=out_path,
                        session_id=session["session_id"],
                        text=result.text,
                        offset_seconds=offset,
                        duration_seconds=duration,
                        language=result.language,
                        confidence=result.confidence,
                        platform=session["platform"],
                    )
            except Exception:
                pass
    except Exception as exc:
        try:
            await websocket.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass
    finally:
        store.end_session(path=out_path, session_id=session["session_id"], platform=session["platform"])
