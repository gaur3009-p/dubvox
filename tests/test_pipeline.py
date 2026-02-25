"""
tests/test_pipeline.py — PolyVox Unit + Integration Tests
Run with: pytest tests/ -v
         pytest tests/ -v -m "not slow"   # Skip model-download tests
"""
import pytest
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestLanguageConfig:
    def test_supported_languages_not_empty(self):
        from config import SUPPORTED_LANGUAGES
        assert len(SUPPORTED_LANGUAGES) > 0

    def test_language_has_required_fields(self):
        from config import SUPPORTED_LANGUAGES
        for name, info in SUPPORTED_LANGUAGES.items():
            assert "code" in info and "whisper" in info and "flag" in info

    def test_english_present(self):
        from config import SUPPORTED_LANGUAGES
        assert "English" in SUPPORTED_LANGUAGES
        assert SUPPORTED_LANGUAGES["English"]["code"] == "eng_Latn"


class TestRoomManager:
    def setup_method(self):
        from services.session.room_manager import RoomManager
        self.mgr = RoomManager()

    def test_create_room(self):
        room = self.mgr.create_room("user1")
        assert len(room.room_code) == 6
        assert room.host_id == "user1"

    def test_join_room(self):
        room = self.mgr.create_room("host1")
        p = self.mgr.join_room(room.room_code, "u2", "Alice", "French")
        assert p.display_name == "Alice"
        assert room.participant_count == 1

    def test_join_nonexistent_room(self):
        with pytest.raises(ValueError):
            self.mgr.join_room("ZZZZZZ", "u1", "Bob", "English")

    def test_leave_room(self):
        room = self.mgr.create_room("host")
        self.mgr.join_room(room.room_code, "u1", "Alice", "English")
        self.mgr.leave_room(room.room_code, "u1")
        assert room.participant_count == 0

    def test_room_code_uniqueness(self):
        codes = {self.mgr.create_room("h").room_code for _ in range(20)}
        assert len(codes) == 20


class TestVADBuffer:
    def test_silence_returns_none(self):
        from services.streaming.stream_processor import VADBuffer
        vad = VADBuffer()
        result = vad.process_chunk(np.zeros(1600, dtype=np.float32))
        assert result is None

    def test_flush_empty_buffer(self):
        from services.streaming.stream_processor import VADBuffer
        assert VADBuffer().flush() is None


class TestAudioUtils:
    def test_normalize_audio(self):
        from utils.audio import normalize_audio
        audio = np.array([0.5, -1.0, 0.8], dtype=np.float32)
        n = normalize_audio(audio, 0.95)
        assert abs(np.abs(n).max() - 0.95) < 0.01

    def test_wav_roundtrip(self):
        from utils.audio import audio_to_wav_bytes, wav_bytes_to_audio
        orig = (np.random.randn(16000) * 0.1).astype(np.float32)
        recovered, sr = wav_bytes_to_audio(audio_to_wav_bytes(orig, 16000))
        assert sr == 16000
        assert np.allclose(orig, recovered, atol=1e-4)


@pytest.mark.slow
class TestASRIntegration:
    def test_transcribe_returns_dict(self):
        from core.asr.whisper_engine import WhisperEngine
        asr = WhisperEngine.get_instance()
        t = np.linspace(0, 2, 32000)
        audio = (np.sin(2 * np.pi * 440 * t) * 0.3).astype(np.float32)
        result = asr.transcribe(audio)
        assert "text" in result and "language" in result


@pytest.mark.slow
class TestNLLBIntegration:
    def test_english_to_french(self):
        from core.translation.nllb_engine import NLLBEngine
        nmt = NLLBEngine.get_instance()
        result = nmt.translate("Hello, how are you?", "eng_Latn", "fra_Latn")
        assert isinstance(result, str) and len(result) > 0
