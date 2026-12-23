"""Local offline speech-to-text transcription powered by faster-whisper."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

SAMPLE_RATE = 16_000


@dataclass
class TranscriptionResult:
    text: str
    language: str
    confidence: float | None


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

    def transcribe_chunk(
        self,
        audio_f32: np.ndarray,
        *,
        model_size: str = "base",
        language: str | None = None,
        device: str = "auto",
        compute_type: str = "auto",
    ) -> TranscriptionResult | None:
        """Transcribe a 16kHz mono float32 audio chunk. Returns None if silent or empty."""
        audio = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
        if audio.size < SAMPLE_RATE // 4:  # < 0.25s
            return None
        if self.is_silent(audio):
            return None

        # Normalize clipping if needed
        max_abs = float(np.max(np.abs(audio)))
        if max_abs > 1.0:
            audio = audio / max_abs

        model = self._get_model(model_size=model_size, device=device, compute_type=compute_type)
        lang_arg = language.strip() if isinstance(language, str) and language.strip() else None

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
        return TranscriptionResult(text=full_text, language=detected_lang, confidence=confidence)
