"""
scripts/download_models.py
───────────────────────────
One-time script to pre-download all required models.
Run this before launching the app to avoid first-run delays.

Usage:
  python scripts/download_models.py
  python scripts/download_models.py --skip-xtts   # Skip XTTS (largest)
  python scripts/download_models.py --whisper tiny  # Use smaller Whisper
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger


def download_whisper(model_name: str = "base"):
    logger.info(f"Downloading Whisper model: {model_name}")
    try:
        from faster_whisper import WhisperModel
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
        logger.success(f"✅ Whisper '{model_name}' downloaded")
    except ImportError:
        import whisper
        model = whisper.load_model(model_name)
        logger.success(f"✅ Whisper '{model_name}' downloaded (openai-whisper)")


def download_nllb(model_name: str = "facebook/nllb-200-distilled-600M"):
    logger.info(f"Downloading NLLB model: {model_name}")
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    logger.success(f"✅ NLLB downloaded: {model_name}")


def download_xtts():
    logger.info("Downloading XTTS-v2 model...")
    from TTS.api import TTS
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=False)
    logger.success("✅ XTTS-v2 downloaded")


def create_default_voice():
    """Create a synthetic default voice sample for testing."""
    import numpy as np
    import soundfile as sf
    from pathlib import Path

    static_dir = Path(__file__).parent.parent / "static"
    static_dir.mkdir(exist_ok=True)
    out_path = static_dir / "default_voice.wav"

    if out_path.exists():
        logger.info("Default voice already exists, skipping")
        return

    # Generate a simple synthetic 5s audio clip (sine waves)
    sr = 22050
    duration = 5
    t = np.linspace(0, duration, sr * duration)
    # Simple voice-like signal
    audio = (
        0.3 * np.sin(2 * np.pi * 150 * t) +
        0.2 * np.sin(2 * np.pi * 300 * t) +
        0.1 * np.sin(2 * np.pi * 600 * t)
    ) * np.exp(-0.2 * t)
    audio = audio.astype(np.float32)

    sf.write(str(out_path), audio, sr)
    logger.success(f"✅ Default voice placeholder created at {out_path}")
    logger.warning("⚠️  This is a synthetic placeholder. Use a real voice recording for best quality.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--whisper", default="base",
                        choices=["tiny", "base", "small", "medium", "large-v3"])
    parser.add_argument("--nllb", default="facebook/nllb-200-distilled-600M")
    parser.add_argument("--skip-xtts", action="store_true")
    parser.add_argument("--skip-whisper", action="store_true")
    parser.add_argument("--skip-nllb", action="store_true")
    args = parser.parse_args()

    logger.info("=== PolyVox Model Downloader ===\n")

    if not args.skip_whisper:
        try:
            download_whisper(args.whisper)
        except Exception as e:
            logger.error(f"Whisper download failed: {e}")

    if not args.skip_nllb:
        try:
            download_nllb(args.nllb)
        except Exception as e:
            logger.error(f"NLLB download failed: {e}")

    if not args.skip_xtts:
        try:
            download_xtts()
        except Exception as e:
            logger.error(f"XTTS download failed: {e}")

    create_default_voice()

    logger.info("\n=== All models ready. Run: python app.py ===")


if __name__ == "__main__":
    main()
