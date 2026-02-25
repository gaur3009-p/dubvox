"""
core/tts/xtts_engine.py
────────────────────────
XTTS-v2 voice cloning and multilingual TTS engine.
Clones voice from reference audio, synthesizes in any supported language.
"""

import io
import os
import numpy as np
import tempfile
from pathlib import Path
from typing import Optional, Tuple
from loguru import logger

from config import (
    XTTS_MODEL, DEVICE, VOICE_PROFILES_DIR,
    TTS_TEMPERATURE, TTS_TOP_K, TTS_TOP_P, TTS_SPEED,
    VOICE_CLONE_MIN_SECONDS, SAMPLE_RATE
)

# XTTS language codes (different from NLLB codes)
XTTS_LANGUAGE_MAP = {
    "English": "en",
    "French": "fr",
    "Spanish": "es",
    "Hindi": "hi",
    "German": "de",
    "Japanese": "ja",
    "Korean": "ko",
    "Chinese (Simplified)": "zh-cn",
    "Portuguese": "pt",
    "Italian": "it",
    "Russian": "ru",
    "Arabic": "ar",
    "Turkish": "tr",
    "Dutch": "nl",
    "Polish": "pl",
    "Indonesian": "id",
    "Vietnamese": "vi",
    "Czech": "cs",
    "Hungarian": "hu",
    "Romanian": "ro",
    "Swedish": "sv",
    "Bulgarian": "bg",
    "Finnish": "fi",
    "Slovak": "sk",
    "Ukrainian": "uk",
    "Croatian": "hr",
}


class XTTSEngine:
    """
    XTTS-v2 engine for multilingual voice-cloned TTS.
    """

    _instance = None

    def __init__(self):
        self.tts = None
        self._loaded = False

    @classmethod
    def get_instance(cls) -> "XTTSEngine":
        if cls._instance is None:
            cls._instance = cls()
            cls._instance._load_model()
        return cls._instance

    def _load_model(self):
        logger.info("Loading XTTS-v2 model (this may take a moment)...")
        try:
            from TTS.api import TTS
            import torch

            use_gpu = DEVICE in ("auto", "cuda")
            if use_gpu:
                use_gpu = torch.cuda.is_available()

            self.tts = TTS(XTTS_MODEL, gpu=use_gpu)
            self._loaded = True
            logger.success("XTTS-v2 model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load XTTS: {e}")
            raise

    def synthesize(
        self,
        text: str,
        language: str,
        speaker_wav: str,
        output_path: Optional[str] = None,
    ) -> Tuple[np.ndarray, int]:
        """
        Synthesize speech in the cloned voice.

        Args:
            text: Text to speak
            language: Language name (e.g. "French") or XTTS code (e.g. "fr")
            speaker_wav: Path to reference audio for voice cloning
            output_path: If provided, also save to file

        Returns:
            Tuple of (audio_array float32, sample_rate)
        """
        if not self._loaded:
            raise RuntimeError("XTTS model not loaded")

        # Resolve language code
        if language in XTTS_LANGUAGE_MAP:
            lang_code = XTTS_LANGUAGE_MAP[language]
        elif language in XTTS_LANGUAGE_MAP.values():
            lang_code = language
        else:
            logger.warning(f"Unknown language '{language}', falling back to English")
            lang_code = "en"

        if not text.strip():
            return np.zeros(0, dtype=np.float32), SAMPLE_RATE

        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name

            self.tts.tts_to_file(
                text=text,
                speaker_wav=speaker_wav,
                language=lang_code,
                file_path=tmp_path,
                speed=TTS_SPEED,
            )

            import soundfile as sf
            audio, sr = sf.read(tmp_path, dtype="float32")
            os.unlink(tmp_path)

            if output_path:
                sf.write(output_path, audio, sr)

            return audio, sr
        except Exception as e:
            logger.error(f"TTS synthesis error: {e}")
            raise

    def synthesize_to_bytes(
        self,
        text: str,
        language: str,
        speaker_wav: str,
    ) -> bytes:
        """Synthesize and return raw WAV bytes."""
        audio, sr = self.synthesize(text, language, speaker_wav)
        import soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, audio, sr, format="WAV")
        return buf.getvalue()

    def get_xtts_languages(self) -> list:
        """Return list of XTTS-supported language names."""
        return list(XTTS_LANGUAGE_MAP.keys())
