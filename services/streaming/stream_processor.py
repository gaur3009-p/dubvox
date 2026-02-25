"""
services/streaming/stream_processor.py
───────────────────────────────────────
Real-time audio stream processor.
Receives audio chunks → VAD → ASR → NMT → TTS → emits translated audio.

Pipeline per utterance:
  Audio chunk
    → Voice Activity Detection (silence detection)
    → Whisper ASR (speech → text)
    → NLLB Translation (source lang → target lang)
    → XTTS Synthesis (text → audio in speaker's cloned voice)
    → Emit translated audio bytes
"""

import asyncio
import io
import time
import numpy as np
import collections
from typing import Callable, Optional, AsyncGenerator
from loguru import logger

from config import (
    SAMPLE_RATE, CHUNK_DURATION_MS, SILENCE_THRESHOLD_MS,
    MIN_VOICE_DURATION_MS, VAD_AGGRESSIVENESS
)


class VADBuffer:
    """
    Voice Activity Detection buffer.
    Accumulates audio chunks and detects utterance boundaries.
    """

    FRAME_DURATION_MS = 30  # VAD works in 10/20/30ms frames

    def __init__(self):
        try:
            import webrtcvad
            self.vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)
            self._use_vad = True
        except ImportError:
            logger.warning("webrtcvad not available, using energy-based VAD")
            self._use_vad = False

        self._audio_buffer = []  # Accumulated float32 samples
        self._is_speaking = False
        self._silence_frames = 0
        self._silence_threshold_frames = int(
            SILENCE_THRESHOLD_MS / self.FRAME_DURATION_MS
        )

    def is_speech(self, frame: bytes, sample_rate: int = 16000) -> bool:
        """Detect if audio frame contains speech."""
        if self._use_vad:
            try:
                return self.vad.is_speech(frame, sample_rate)
            except Exception:
                pass
        # Energy-based fallback
        audio = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
        energy = np.sqrt(np.mean(audio ** 2))
        return energy > 0.01

    def process_chunk(
        self, audio_chunk: np.ndarray, sample_rate: int = 16000
    ) -> Optional[np.ndarray]:
        """
        Process incoming audio chunk through VAD.

        Returns:
            Complete utterance as numpy array when speech ends,
            None if still collecting or silence.
        """
        self._audio_buffer.extend(audio_chunk.tolist())

        # Convert to int16 for VAD
        frame_samples = int(sample_rate * self.FRAME_DURATION_MS / 1000)
        frame_bytes = (audio_chunk * 32767).astype(np.int16).tobytes()

        is_speech = self.is_speech(frame_bytes[:frame_samples * 2], sample_rate)

        if is_speech:
            self._is_speaking = True
            self._silence_frames = 0
            return None
        else:
            if self._is_speaking:
                self._silence_frames += 1
                if self._silence_frames >= self._silence_threshold_frames:
                    # End of utterance detected
                    utterance = np.array(self._audio_buffer, dtype=np.float32)
                    self._audio_buffer = []
                    self._is_speaking = False
                    self._silence_frames = 0

                    min_samples = int(sample_rate * MIN_VOICE_DURATION_MS / 1000)
                    if len(utterance) >= min_samples:
                        return utterance
            return None

    def flush(self) -> Optional[np.ndarray]:
        """Force-flush remaining buffer (e.g., when call ends)."""
        if self._audio_buffer and self._is_speaking:
            utterance = np.array(self._audio_buffer, dtype=np.float32)
            self._audio_buffer = []
            self._is_speaking = False
            return utterance
        self._audio_buffer = []
        return None


class StreamProcessor:
    """
    Full ASR → NMT → TTS pipeline for one participant's audio stream.
    Runs asynchronously, calling emit_callback with translated audio bytes.
    """

    def __init__(
        self,
        source_language: str,
        target_language: str,
        speaker_wav: str,
        emit_callback: Callable[[bytes, str, str], None],
        user_id: str = "unknown",
    ):
        """
        Args:
            source_language: Language being spoken (e.g. "Hindi")
            target_language: Language to translate into (e.g. "French")
            speaker_wav: Reference audio path for TTS voice cloning
            emit_callback: async fn(audio_bytes, original_text, translated_text)
            user_id: For logging
        """
        self.source_language = source_language
        self.target_language = target_language
        self.speaker_wav = speaker_wav
        self.emit_callback = emit_callback
        self.user_id = user_id

        self._vad = VADBuffer()
        self._queue = asyncio.Queue(maxsize=10)
        self._running = False
        self._worker_task = None

    async def start(self):
        """Start the processing worker."""
        self._running = True
        self._worker_task = asyncio.create_task(self._worker())
        logger.info(f"[{self.user_id}] Stream processor started: {self.source_language} → {self.target_language}")

    async def stop(self):
        """Stop the worker and flush remaining audio."""
        self._running = False
        remaining = self._vad.flush()
        if remaining is not None:
            await self._queue.put(remaining)
        await self._queue.put(None)  # Sentinel
        if self._worker_task:
            await self._worker_task

    async def push_audio(self, audio_chunk: np.ndarray):
        """Push audio chunk into the VAD → queue pipeline."""
        utterance = self._vad.process_chunk(audio_chunk)
        if utterance is not None:
            try:
                self._queue.put_nowait(utterance)
            except asyncio.QueueFull:
                logger.warning(f"[{self.user_id}] Audio queue full, dropping utterance")

    async def _worker(self):
        """Worker that drains the queue and processes utterances."""
        from core.asr.whisper_engine import WhisperEngine
        from core.translation.nllb_engine import NLLBEngine
        from core.tts.xtts_engine import XTTSEngine

        asr = WhisperEngine.get_instance()
        nmt = NLLBEngine.get_instance()
        tts = XTTSEngine.get_instance()

        from config import SUPPORTED_LANGUAGES
        src_whisper = SUPPORTED_LANGUAGES.get(self.source_language, {}).get("whisper")

        while True:
            try:
                utterance = await asyncio.wait_for(self._queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                if not self._running:
                    break
                continue

            if utterance is None:
                break

            t_start = time.perf_counter()

            try:
                # 1. ASR
                asr_result = asr.transcribe(utterance, language=src_whisper)
                original_text = asr_result["text"]
                if not original_text.strip():
                    continue

                # 2. Translation
                if self.source_language == self.target_language:
                    translated_text = original_text
                else:
                    translated_text = nmt.translate_by_language_name(
                        original_text, self.source_language, self.target_language
                    )

                # 3. TTS synthesis in cloned voice
                audio_bytes = tts.synthesize_to_bytes(
                    text=translated_text,
                    language=self.target_language,
                    speaker_wav=self.speaker_wav,
                )

                elapsed = time.perf_counter() - t_start
                logger.debug(
                    f"[{self.user_id}] Pipeline {elapsed:.2f}s: "
                    f"{original_text[:30]!r} → {translated_text[:30]!r}"
                )

                # 4. Emit
                await self.emit_callback(audio_bytes, original_text, translated_text)

            except Exception as e:
                logger.error(f"[{self.user_id}] Pipeline error: {e}")
