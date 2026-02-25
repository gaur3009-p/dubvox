# 🎙 PolyVox — Multilingual Real-Time Voice Translation Platform

> **Enterprise-grade multilingual voice cloning + live conversation translation, fully open-source using free-tier models.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Gradio](https://img.shields.io/badge/UI-Gradio-orange.svg)](https://gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Docker Ready](https://img.shields.io/badge/Docker-Ready-blue.svg)](docker/)

---

## 🌟 What is PolyVox?

PolyVox lets you:

1. **Clone any voice** from 30 seconds of audio (using XTTS-v2 — free, local, open-source)
2. **Translate & synthesize** speech into 20+ languages in the cloned voice
3. **Have live conversations** across language barriers — Person A speaks Hindi, Person B speaks French. Each hears the other **in their own language, in the other person's voice**, in real-time
4. **Run it entirely locally** — no API keys required for core features (uses Whisper, NLLB-200, XTTS-v2)

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Gradio UI (app.py)                    │
│   Voice Clone Tab │ Translate Tab │ Live Meet Tab        │
└────────────┬──────────────────────────────┬─────────────┘
             │                              │
    ┌────────▼─────────┐        ┌──────────▼──────────┐
    │   Core Pipeline   │        │   Live Meet Engine  │
    │                   │        │   (WebRTC / WebSock)│
    │  1. ASR (Whisper) │        │                     │
    │  2. NMT (NLLB200) │        │  - Room management  │
    │  3. TTS (XTTS-v2) │        │  - Stream relay     │
    └────────┬──────────┘        │  - Per-user voice   │
             │                   └─────────────────────┘
    ┌────────▼──────────┐
    │  Voice Clone Store│
    │  (local embeddings│
    │   + model files)  │
    └───────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- 8GB+ RAM (16GB recommended for XTTS)
- CUDA GPU optional but recommended (CPU works too, slower)
- `ffmpeg` installed

### 1. Clone & Install

```bash
git clone https://github.com/your-org/polyvox.git
cd polyvox
pip install -r requirements.txt
```

### 2. Download Models (first run only)

```bash
python scripts/download_models.py
```

This downloads:
- `openai/whisper-large-v3` (~3GB) — speech recognition
- `facebook/nllb-200-distilled-600M` (~2.4GB) — translation
- `tts_models/multilingual/multi-dataset/xtts_v2` (~1.8GB) — voice synthesis

### 3. Launch

```bash
python app.py
```

Open `http://localhost:7860` in your browser.

---

## 📦 Features by Tab

### 🎙 Voice Clone
- Upload 30-sec+ audio → get a reusable voice model saved locally
- Train on longer recordings for higher accuracy

### 🌍 Translate & Speak
- Upload audio or type text
- Select source + target language
- Choose a saved voice clone
- Get translated audio in the cloned voice

### 📞 Live Meet (Google Meet style)
- Create or join a room with a room code
- Each participant sets their language
- All speech is captured → translated → re-synthesized → streamed back
- Participants hear each other in their own language, in each other's voices

---

## 🔧 Free Models Used

| Component | Model | License |
|-----------|-------|---------|
| Speech-to-Text | `openai/whisper-large-v3` | MIT |
| Translation | `facebook/nllb-200-distilled-600M` | CC-BY-NC-4.0 |
| Voice Clone + TTS | `coqui/XTTS-v2` | CPML (free for non-commercial) |
| VAD | `silero-vad` | MIT |

> For commercial use, replace NLLB with Helsinki-NLP/opus-mt-* models (MIT licensed).

---

## 🐳 Docker

```bash
docker-compose up
```

See `docker/` for GPU-enabled compose file.

---

## 📁 Project Structure

```
polyvox/
├── app.py                  # Main Gradio application entry point
├── requirements.txt        # Python dependencies
├── config.py              # Global configuration
├── app/
│   ├── pages/             # Gradio tab definitions
│   │   ├── voice_clone.py
│   │   ├── translate.py
│   │   └── live_meet.py
│   └── components/        # Shared UI components
│       └── ui_helpers.py
├── core/
│   ├── asr/               # Speech recognition
│   │   └── whisper_engine.py
│   ├── tts/               # Text-to-speech + voice clone
│   │   └── xtts_engine.py
│   ├── translation/       # NMT translation
│   │   └── nllb_engine.py
│   └── voice_clone/       # Voice profile management
│       └── clone_manager.py
├── services/
│   ├── webrtc/            # WebRTC signaling server
│   │   └── signaling.py
│   ├── streaming/         # Audio stream processor
│   │   └── stream_processor.py
│   └── session/           # Room & session management
│       └── room_manager.py
├── utils/
│   ├── audio.py           # Audio preprocessing utilities
│   └── languages.py       # Language code mappings
├── scripts/
│   └── download_models.py # One-time model downloader
├── tests/                 # Unit & integration tests
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
└── docs/
    └── API.md
```

---

## 🌐 Supported Languages

English, French, Spanish, Hindi, German, Japanese, Korean, Mandarin, Portuguese, Italian, Russian, Arabic, Turkish, Dutch, Polish, Indonesian, Vietnamese, Thai, Tamil, Bengali, Swahili, Ukrainian + more via NLLB-200 (200 languages total).

---

## 📜 License

MIT — see [LICENSE](LICENSE)
