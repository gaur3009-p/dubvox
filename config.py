"""
config.py — Global configuration for PolyVox
All settings can be overridden via environment variables or .env file.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─── Paths ────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
VOICE_PROFILES_DIR = BASE_DIR / "voice_profiles"
TEMP_DIR = BASE_DIR / "temp"
STATIC_DIR = BASE_DIR / "static"

for d in [MODELS_DIR, VOICE_PROFILES_DIR, TEMP_DIR, STATIC_DIR]:
    d.mkdir(exist_ok=True)

# ─── Model Settings ───────────────────────────────────────────
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
# Options: "tiny", "base", "small", "medium", "large-v3"
# "base" is good balance of speed vs accuracy for demo
# Use "large-v3" for production quality

NLLB_MODEL = os.getenv("NLLB_MODEL", "facebook/nllb-200-distilled-600M")
# Options:
#   "facebook/nllb-200-distilled-600M"  — fast, ~2.4GB
#   "facebook/nllb-200-1.3B"            — better quality, ~5GB
#   "facebook/nllb-200-3.3B"            — best quality, ~13GB

XTTS_MODEL = os.getenv("XTTS_MODEL", "tts_models/multilingual/multi-dataset/xtts_v2")

# ─── Hardware ─────────────────────────────────────────────────
DEVICE = os.getenv("DEVICE", "auto")  # "auto", "cuda", "cpu", "mps"
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "int8")  # for faster-whisper: "int8", "float16", "float32"

# ─── Audio Settings ───────────────────────────────────────────
SAMPLE_RATE = 16000           # Hz — standard for speech models
CHUNK_DURATION_MS = 500       # ms — streaming chunk size
VAD_AGGRESSIVENESS = 2        # 0-3, higher = more aggressive silence detection
MIN_VOICE_DURATION_MS = 200   # Minimum speech duration to process
SILENCE_THRESHOLD_MS = 800    # Silence gap to trigger end-of-utterance

# ─── Translation Settings ─────────────────────────────────────
MAX_TRANSLATION_LENGTH = 512  # tokens
TRANSLATION_BEAM_SIZE = 4

# ─── TTS Settings ─────────────────────────────────────────────
TTS_TEMPERATURE = 0.75
TTS_TOP_K = 50
TTS_TOP_P = 0.85
TTS_SPEED = 1.0
VOICE_CLONE_MIN_SECONDS = 6   # Minimum audio for voice cloning
VOICE_CLONE_IDEAL_SECONDS = 30  # Ideal audio duration

# ─── Server Settings ──────────────────────────────────────────
GRADIO_HOST = os.getenv("GRADIO_HOST", "0.0.0.0")
GRADIO_PORT = int(os.getenv("GRADIO_PORT", 7860))
GRADIO_SHARE = os.getenv("GRADIO_SHARE", "false").lower() == "true"

SIGNALING_HOST = os.getenv("SIGNALING_HOST", "0.0.0.0")
SIGNALING_PORT = int(os.getenv("SIGNALING_PORT", 8765))

# ─── Room Settings ────────────────────────────────────────────
MAX_ROOM_PARTICIPANTS = 10    # Free tier limit
MAX_ROOM_DURATION_MINUTES = 60
ROOM_CODE_LENGTH = 6

# ─── Languages ────────────────────────────────────────────────
SUPPORTED_LANGUAGES = {
    "English": {"code": "eng_Latn", "whisper": "en", "flag": "🇺🇸"},
    "French": {"code": "fra_Latn", "whisper": "fr", "flag": "🇫🇷"},
    "Spanish": {"code": "spa_Latn", "whisper": "es", "flag": "🇪🇸"},
    "Hindi": {"code": "hin_Deva", "whisper": "hi", "flag": "🇮🇳"},
    "German": {"code": "deu_Latn", "whisper": "de", "flag": "🇩🇪"},
    "Japanese": {"code": "jpn_Jpan", "whisper": "ja", "flag": "🇯🇵"},
    "Korean": {"code": "kor_Hang", "whisper": "ko", "flag": "🇰🇷"},
    "Chinese (Simplified)": {"code": "zho_Hans", "whisper": "zh", "flag": "🇨🇳"},
    "Portuguese": {"code": "por_Latn", "whisper": "pt", "flag": "🇵🇹"},
    "Italian": {"code": "ita_Latn", "whisper": "it", "flag": "🇮🇹"},
    "Russian": {"code": "rus_Cyrl", "whisper": "ru", "flag": "🇷🇺"},
    "Arabic": {"code": "arb_Arab", "whisper": "ar", "flag": "🇸🇦"},
    "Turkish": {"code": "tur_Latn", "whisper": "tr", "flag": "🇹🇷"},
    "Dutch": {"code": "nld_Latn", "whisper": "nl", "flag": "🇳🇱"},
    "Polish": {"code": "pol_Latn", "whisper": "pl", "flag": "🇵🇱"},
    "Indonesian": {"code": "ind_Latn", "whisper": "id", "flag": "🇮🇩"},
    "Vietnamese": {"code": "vie_Latn", "whisper": "vi", "flag": "🇻🇳"},
    "Thai": {"code": "tha_Thai", "whisper": "th", "flag": "🇹🇭"},
    "Tamil": {"code": "tam_Taml", "whisper": "ta", "flag": "🇮🇳"},
    "Bengali": {"code": "ben_Beng", "whisper": "bn", "flag": "🇧🇩"},
    "Ukrainian": {"code": "ukr_Cyrl", "whisper": "uk", "flag": "🇺🇦"},
    "Swedish": {"code": "swe_Latn", "whisper": "sv", "flag": "🇸🇪"},
}
