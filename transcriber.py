"""Local offline speech-to-text transcription powered by faster-whisper."""

from __future__ import annotations

import math
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 16_000
DEFAULT_LANGUAGE = "en"


def normalize_language(language: str | None) -> str | None:
    """Normalize language parameter: 'auto' or empty string -> None (auto-detect)."""
    if language is None:
        return DEFAULT_LANGUAGE
    cleaned = language.strip().lower()
    if not cleaned or cleaned == "auto":
        return None
    return cleaned


@dataclass
class TranscriptionResult:
    text: str
    language: str
    confidence: float | None
    duration_seconds: float = 0.0


class SessionAudioBuffer:
    """Thread-safe disk-backed 16kHz float32 PCM buffer for full-session re-transcription."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        tmp = tempfile.NamedTemporaryFile(prefix="streamscribe_", suffix=".f32", delete=False)
        self._path = Path(tmp.name)
        self._file = tmp
        self._sample_count = 0
        self._closed = False

    @property
    def sample_count(self) -> int:
        with self._lock:
            return self._sample_count

    @property
    def duration_seconds(self) -> float:
        return self.sample_count / SAMPLE_RATE

    def append(self, audio_f32: np.ndarray) -> None:
        arr = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        with self._lock:
            if self._closed:
                return
            self._file.write(arr.tobytes())
            self._sample_count += arr.size

    def read_all(self) -> np.ndarray:
        with self._lock:
            if self._sample_count == 0 or not self._path.exists():
                return np.empty(0, dtype=np.float32)
            self._file.flush()
            return np.fromfile(self._path, dtype=np.float32)

    def cleanup(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                try:
                    self._file.close()
                except Exception:
                    pass
            try:
                if self._path.exists():
                    os.unlink(self._path)
            except OSError:
                pass


def format_segments_as_note(
    segments: list[tuple[float, float, str]],
    *,
    paragraph_pause_seconds: float = 1.6,
    max_chars_per_paragraph: int = 550,
) -> str:
    """Join timestamped Whisper segments into clean, natural paragraphs."""
    paragraphs: list[str] = []
    current: list[str] = []
    current_len = 0
    prev_end: float | None = None

    for start, end, raw_text in segments:
        txt = " ".join((raw_text or "").strip().split())
        if not txt:
            continue

        should_break = False
        if current and prev_end is not None:
            gap = start - prev_end
            if gap >= paragraph_pause_seconds:
                should_break = True
            elif current_len >= max_chars_per_paragraph and current[-1].endswith((".", "!", "?")):
                should_break = True

        if should_break:
            paragraphs.append(" ".join(current))
            current = []
            current_len = 0

        current.append(txt)
        current_len += len(txt) + 1
        prev_end = end

    if current:
        paragraphs.append(" ".join(current))

    return "\n\n".join(paragraphs).strip()


class LocalWhisperTranscriber:
    """Thread-safe wrapper around faster-whisper with model caching and silence gating."""

    def __init__(self, silence_rms_threshold: float = 0.003) -> None:
        self.silence_rms_threshold = silence_rms_threshold
        self._models: dict[tuple[str, str, str], Any] = {}
        self._lock = threading.Lock()

    def _get_model(self, model_size: str = "base", device: str = "auto", compute_type: str = "auto") -> Any:
        key = (model_size, device, compute_type)
        with self._lock:
            if key in self._models:
                return self._models[key]

            from faster_whisper import WhisperModel

            resolved_device = device
            resolved_compute = compute_type
            if device == "auto":
                try:
                    import ctranslate2

                    if ctranslate2.get_cuda_device_count() > 0:
                        resolved_device = "cuda"
                        resolved_compute = "float16" if compute_type == "auto" else compute_type
                    else:
                        resolved_device = "cpu"
                        resolved_compute = "int8" if compute_type == "auto" else compute_type
                except Exception:
                    resolved_device = "cpu"
                    resolved_compute = "int8" if compute_type == "auto" else compute_type
            elif compute_type == "auto":
                resolved_compute = "float16" if resolved_device == "cuda" else "int8"

            model = WhisperModel(model_size, device=resolved_device, compute_type=resolved_compute)
            self._models[key] = model
            return model

    def is_silent(self, audio_f32: np.ndarray) -> bool:
        if audio_f32.size == 0:
            return True
        rms = float(np.sqrt(np.mean(np.square(audio_f32, dtype=np.float64))))
        return rms < self.silence_rms_threshold

    def _prepare_audio(self, audio_f32: np.ndarray) -> np.ndarray | None:
        audio = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
        if audio.size < SAMPLE_RATE // 4:  # < 0.25s
            return None
        if self.is_silent(audio):
            return None

        max_abs = float(np.max(np.abs(audio)))
        if max_abs > 1.0:
            audio = audio / max_abs
        return audio

    def transcribe_chunk(
        self,
        audio_f32: np.ndarray,
        *,
        model_size: str = "base",
        language: str | None = DEFAULT_LANGUAGE,
        device: str = "auto",
        compute_type: str = "auto",
    ) -> TranscriptionResult | None:
        """Fast live-preview transcription for a short 16kHz mono float32 chunk."""
        audio = self._prepare_audio(audio_f32)
        if audio is None:
            return None

        model = self._get_model(model_size=model_size, device=device, compute_type=compute_type)
        lang_arg = normalize_language(language)

        segments_iter, info = model.transcribe(
            audio,
            language=lang_arg,
            beam_size=1,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 350},
            condition_on_previous_text=False,
        )

        texts: list[str] = []
        logprobs: list[float] = []
        for seg in segments_iter:
            txt = (seg.text or "").strip()
            if txt:
                texts.append(txt)
                if hasattr(seg, "avg_logprob") and seg.avg_logprob is not None:
                    logprobs.append(float(seg.avg_logprob))

        full_text = " ".join(texts).strip()
        if not full_text:
            return None

        confidence: float | None = None
        if logprobs:
            avg_lp = sum(logprobs) / len(logprobs)
            confidence = max(0.0, min(1.0, math.exp(avg_lp)))

        detected_lang = getattr(info, "language", None) or lang_arg or "auto"
        return TranscriptionResult(
            text=full_text,
            language=detected_lang,
            confidence=confidence,
            duration_seconds=round(audio.size / SAMPLE_RATE, 2),
        )

    def transcribe_full_audio(
        self,
        audio_f32: np.ndarray,
        *,
        model_size: str = "base",
        language: str | None = DEFAULT_LANGUAGE,
        device: str = "auto",
        compute_type: str = "auto",
        paragraph_pause_seconds: float = 1.6,
    ) -> TranscriptionResult | None:
        """High-accuracy full-session transcription formatted into clean paragraphs."""
        audio = self._prepare_audio(audio_f32)
        if audio is None:
            return None

        model = self._get_model(model_size=model_size, device=device, compute_type=compute_type)
        lang_arg = normalize_language(language)

        segments_iter, info = model.transcribe(
            audio,
            language=lang_arg,
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=True,
            no_speech_threshold=0.6,
            compression_ratio_threshold=2.4,
        )

        timed_segments: list[tuple[float, float, str]] = []
        logprobs: list[float] = []
        for seg in segments_iter:
            txt = (seg.text or "").strip()
            if txt:
                start = float(getattr(seg, "start", 0.0) or 0.0)
                end = float(getattr(seg, "end", start) or start)
                timed_segments.append((start, end, txt))
                if hasattr(seg, "avg_logprob") and seg.avg_logprob is not None:
                    logprobs.append(float(seg.avg_logprob))

        formatted_note = format_segments_as_note(
            timed_segments,
            paragraph_pause_seconds=paragraph_pause_seconds,
        )
        if not formatted_note:
            return None

        confidence: float | None = None
        if logprobs:
            avg_lp = sum(logprobs) / len(logprobs)
            confidence = max(0.0, min(1.0, math.exp(avg_lp)))

        detected_lang = getattr(info, "language", None) or lang_arg or "auto"
        return TranscriptionResult(
            text=formatted_note,
            language=detected_lang,
            confidence=confidence,
            duration_seconds=round(audio.size / SAMPLE_RATE, 2),
        )
