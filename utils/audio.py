"""
utils/audio.py — Audio preprocessing utilities
"""

import io
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
from loguru import logger


def load_audio(file_path: str, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """Load audio file, convert to mono float32, resample."""
    import soundfile as sf
    import librosa

    audio, sr = sf.read(file_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    return audio, sr


def audio_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """Convert numpy array to WAV bytes."""
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV")
    return buf.getvalue()


def wav_bytes_to_audio(wav_bytes: bytes) -> Tuple[np.ndarray, int]:
    """Convert WAV bytes to numpy array."""
    import soundfile as sf
    buf = io.BytesIO(wav_bytes)
    audio, sr = sf.read(buf, dtype="float32")
    return audio, sr


def get_audio_duration(file_path: str) -> float:
    """Get duration of audio file in seconds."""
    import soundfile as sf
    info = sf.info(file_path)
    return info.duration


def normalize_audio(audio: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Normalize audio to target peak level."""
    max_val = np.abs(audio).max()
    if max_val > 0:
        return audio / max_val * target_peak
    return audio


def trim_silence(audio: np.ndarray, sr: int, threshold_db: float = -40) -> np.ndarray:
    """Trim leading and trailing silence."""
    try:
        import librosa
        audio_trimmed, _ = librosa.effects.trim(audio, top_db=abs(threshold_db))
        return audio_trimmed
    except ImportError:
        return audio


def is_valid_audio_file(file_path: str) -> Tuple[bool, str]:
    """Validate that a file is a readable audio file."""
    try:
        import soundfile as sf
        info = sf.info(file_path)
        if info.duration < 1.0:
            return False, f"Audio too short: {info.duration:.1f}s (min 1s)"
        return True, f"Valid audio: {info.duration:.1f}s, {info.samplerate}Hz"
    except Exception as e:
        return False, f"Invalid audio file: {e}"
