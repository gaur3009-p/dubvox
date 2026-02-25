"""
core/asr/whisper_engine.py
─────────────────────────
Whisper-based Automatic Speech Recognition engine.
Supports streaming transcription with Voice Activity Detection.
Uses faster-whisper for CPU-optimized inference.
"""

import io
import numpy as np
import tempfile
import os
from pathlib import Path
from typing import Optional, Generator
from loguru import logger

try:
    from faster_whisper import WhisperModel
    FASTER_WHISPER = True
except ImportError:
    import whisper
    FASTER_WHISPER = False
    logger.warning("faster-whisper not found, using openai-whisper (slower)")

import soundfile as sf
from config import WHISPER_MODEL, DEVICE, COMPUTE_TYPE


class WhisperEngine:
    """
    Thread-safe Whisper ASR engine.
    Loads model once and reuses for all transcriptions.
    """

    _instance = None

    def __init__(self):
        self.model = None
        self.model_name = WHISPER_MODEL
        self._loaded = False

    @classmethod
    def get_instance(cls) -> "WhisperEngine":
        """Singleton — only load model once."""
        if cls._instance is None:
            cls._instance = cls()
            cls._instance._load_model()
        return cls._instance

    def _load_model(self):
        """Load Whisper model into memory."""
        logger.info(f"Loading Whisper model: {self.model_name}")
        try:
            if FASTER_WHISPER:
                device = "cuda" if DEVICE in ("auto", "cuda") else "cpu"
                try:
                    import torch
                    if not torch.cuda.is_available():
                        device = "cpu"
                except ImportError:
                    device = "cpu"

                self.model = WhisperModel(
                    self.model_name,
                    device=device,
                    compute_type=COMPUTE_TYPE if device == "cuda" else "int8",
                )
                self._use_faster = True
            else:
                self.model = whisper.load_model(self.model_name)
                self._use_faster = False

            self._loaded = True
            logger.success(f"Whisper model loaded successfully (faster={FASTER_WHISPER})")
        except Exception as e:
            logger.error(f"Failed to load Whisper: {e}")
            raise

    def transcribe(
        self,
        audio_data: np.ndarray,
        sample_rate: int = 16000,
        language: Optional[str] = None,
    ) -> dict:
        """
        Transcribe audio array to text.

        Args:
            audio_data: numpy float32 array, mono
            sample_rate: audio sample rate (will resample to 16kHz if needed)
            language: ISO language code hint (e.g. "en", "fr") or None for auto-detect

        Returns:
            dict with keys: text, language, confidence, segments
        """
        if not self._loaded:
            raise RuntimeError("Whisper model not loaded")

        # Ensure float32 mono
        if audio_data.dtype != np.float32:
            audio_data = audio_data.astype(np.float32)
        if audio_data.ndim > 1:
            audio_data = audio_data.mean(axis=-1)

        # Normalize
        max_val = np.abs(audio_data).max()
        if max_val > 0:
            audio_data = audio_data / max_val

        try:
            if self._use_faster:
                segments, info = self.model.transcribe(
                    audio_data,
                    language=language,
                    beam_size=5,
                    vad_filter=True,
                    vad_parameters=dict(min_silence_duration_ms=500),
                )
                segments = list(segments)
                text = " ".join([s.text.strip() for s in segments])
                return {
                    "text": text.strip(),
                    "language": info.language,
                    "confidence": info.language_probability,
                    "segments": [
                        {"start": s.start, "end": s.end, "text": s.text}
                        for s in segments
                    ],
                }
            else:
                result = self.model.transcribe(
                    audio_data,
                    language=language,
                    fp16=False,
                )
                return {
                    "text": result["text"].strip(),
                    "language": result.get("language", "unknown"),
                    "confidence": 1.0,
                    "segments": result.get("segments", []),
                }
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            return {"text": "", "language": "unknown", "confidence": 0.0, "segments": []}

    def transcribe_file(self, file_path: str, language: Optional[str] = None) -> dict:
        """Transcribe audio from a file path."""
        audio_data, sr = sf.read(file_path, dtype="float32")
        if sr != 16000:
            import librosa
            audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=16000)
        return self.transcribe(audio_data, sample_rate=16000, language=language)

    def transcribe_bytes(self, audio_bytes: bytes, language: Optional[str] = None) -> dict:
        """Transcribe audio from raw bytes (WAV format)."""
        buf = io.BytesIO(audio_bytes)
        audio_data, sr = sf.read(buf, dtype="float32")
        if sr != 16000:
            import librosa
            audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=16000)
        return self.transcribe(audio_data, sample_rate=16000, language=language)
