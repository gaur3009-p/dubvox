"""
core/voice_clone/clone_manager.py
──────────────────────────────────
Manages voice profile storage, loading, and metadata.
Voice profiles = reference audio files saved on disk.
"""

import json
import shutil
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Optional
import soundfile as sf
import numpy as np
from loguru import logger

from config import VOICE_PROFILES_DIR, VOICE_CLONE_MIN_SECONDS, SAMPLE_RATE


class VoiceProfile:
    def __init__(self, name: str, audio_path: str, duration_s: float, created_at: str):
        self.name = name
        self.audio_path = audio_path
        self.duration_s = duration_s
        self.created_at = created_at

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "audio_path": self.audio_path,
            "duration_s": self.duration_s,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "VoiceProfile":
        return cls(**d)


class VoiceCloneManager:
    """
    Manages saving, loading, and listing voice profiles.
    Each profile stores a high-quality reference audio file
    used by XTTS-v2 for voice cloning.
    """

    PROFILES_INDEX = VOICE_PROFILES_DIR / "profiles.json"

    def __init__(self):
        self._profiles: dict[str, VoiceProfile] = {}
        self._load_index()

    def _load_index(self):
        """Load profile metadata from disk index."""
        if self.PROFILES_INDEX.exists():
            try:
                with open(self.PROFILES_INDEX) as f:
                    data = json.load(f)
                self._profiles = {
                    k: VoiceProfile.from_dict(v) for k, v in data.items()
                }
                logger.info(f"Loaded {len(self._profiles)} voice profiles")
            except Exception as e:
                logger.warning(f"Could not load profiles index: {e}")
                self._profiles = {}

    def _save_index(self):
        """Save profile metadata to disk."""
        with open(self.PROFILES_INDEX, "w") as f:
            json.dump({k: v.to_dict() for k, v in self._profiles.items()}, f, indent=2)

    def create_profile(
        self,
        name: str,
        audio_path: str,
        override: bool = False,
    ) -> VoiceProfile:
        """
        Create a new voice profile from an audio file.

        Args:
            name: Human-readable profile name (e.g. "Alice")
            audio_path: Path to the reference audio (WAV, MP3, etc.)
            override: If True, overwrite existing profile with same name

        Returns:
            VoiceProfile object

        Raises:
            ValueError: If audio too short or name conflict
        """
        name = name.strip()
        if not name:
            raise ValueError("Voice profile name cannot be empty")

        if name in self._profiles and not override:
            raise ValueError(f"Profile '{name}' already exists. Use override=True to replace.")

        # Validate audio
        audio, sr = sf.read(audio_path, dtype="float32")
        duration = len(audio) / sr

        if duration < VOICE_CLONE_MIN_SECONDS:
            raise ValueError(
                f"Audio too short: {duration:.1f}s. "
                f"Minimum required: {VOICE_CLONE_MIN_SECONDS}s. "
                f"Ideal: 30+ seconds for best quality."
            )

        # Save audio to profiles directory
        profile_dir = VOICE_PROFILES_DIR / name.replace(" ", "_")
        profile_dir.mkdir(exist_ok=True)

        dest_path = profile_dir / "reference.wav"

        # Preprocess: resample to 22050 Hz (XTTS preferred), normalize, mono
        if audio.ndim > 1:
            audio = audio.mean(axis=-1)
        max_val = np.abs(audio).max()
        if max_val > 0:
            audio = audio / max_val * 0.95

        import librosa
        if sr != 22050:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=22050)
            sr = 22050

        sf.write(str(dest_path), audio, sr)

        profile = VoiceProfile(
            name=name,
            audio_path=str(dest_path),
            duration_s=round(duration, 2),
            created_at=datetime.utcnow().isoformat(),
        )
        self._profiles[name] = profile
        self._save_index()

        logger.success(f"Created voice profile: '{name}' ({duration:.1f}s)")
        return profile

    def get_profile(self, name: str) -> Optional[VoiceProfile]:
        return self._profiles.get(name)

    def list_profiles(self) -> list[str]:
        """Return list of profile names."""
        return list(self._profiles.keys())

    def delete_profile(self, name: str) -> bool:
        if name not in self._profiles:
            return False
        profile = self._profiles.pop(name)
        profile_dir = Path(profile.audio_path).parent
        if profile_dir.exists():
            shutil.rmtree(profile_dir)
        self._save_index()
        logger.info(f"Deleted voice profile: '{name}'")
        return True

    def get_audio_path(self, name: str) -> Optional[str]:
        profile = self.get_profile(name)
        return profile.audio_path if profile else None
