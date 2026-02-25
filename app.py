"""
app.py — PolyVox Main Entry Point
──────────────────────────────────
Launches:
  1. The Gradio web UI on port 7860
  2. The WebSocket signaling server on port 8765 (background thread)

Usage:
  python app.py
  python app.py --share          # Public Gradio URL
  python app.py --whisper large-v3
"""

import argparse
import asyncio
import threading
import sys
import os
from pathlib import Path
from loguru import logger

# ─── Configure logging ──────────────────────────────────────────
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> - {message}",
    level="INFO",
)
logger.add("logs/polyvox_{time:YYYY-MM-DD}.log", rotation="1 day", retention="7 days", level="DEBUG")
Path("logs").mkdir(exist_ok=True)

import gradio as gr
from config import GRADIO_HOST, GRADIO_PORT, GRADIO_SHARE, SIGNALING_PORT


# ─── Custom CSS ─────────────────────────────────────────────────
CUSTOM_CSS = """
/* PolyVox — Dark enterprise theme */
:root {
    --color-accent: #00e5ff;
}

body, .gradio-container {
    background-color: #060810 !important;
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

.gradio-container {
    max-width: 1400px !important;
}

/* Header */
h1, h2, h3, h4 {
    color: #e8eaf0 !important;
}

/* Tabs */
.tab-nav button {
    background: #0d1117 !important;
    color: #5a6478 !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 8px 8px 0 0 !important;
    font-weight: 500 !important;
    font-size: 15px !important;
    padding: 10px 20px !important;
}
.tab-nav button.selected {
    background: #141b26 !important;
    color: #00e5ff !important;
    border-bottom-color: transparent !important;
}

/* Inputs */
input, textarea, select {
    background: #141b26 !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    color: #e8eaf0 !important;
    border-radius: 8px !important;
}

/* Groups */
.gr-group, .group {
    background: #0d1117 !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 16px !important;
    padding: 20px !important;
}

/* Primary buttons */
.gr-button-primary {
    background: linear-gradient(135deg, #00e5ff, #0099cc) !important;
    color: #000 !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 10px !important;
}
.gr-button-primary:hover {
    box-shadow: 0 0 20px rgba(0, 229, 255, 0.4) !important;
    transform: translateY(-1px) !important;
}

/* Secondary buttons */
.gr-button-secondary {
    background: transparent !important;
    color: #e8eaf0 !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    border-radius: 10px !important;
}

/* Labels */
label, .gr-label {
    color: #8892a4 !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    letter-spacing: 0.3px !important;
}

/* Markdown */
.prose, .gr-markdown {
    color: #c8cdd6 !important;
}
.prose code {
    background: #141b26 !important;
    color: #00e5ff !important;
    border-radius: 4px !important;
    padding: 1px 6px !important;
}
.prose h3 { border-bottom: 1px solid rgba(255,255,255,0.08) !important; padding-bottom: 8px !important; }
.prose blockquote {
    border-left: 3px solid #00e5ff !important;
    color: #8892a4 !important;
    background: rgba(0,229,255,0.05) !important;
    padding: 8px 16px !important;
    border-radius: 0 8px 8px 0 !important;
}

/* Audio components */
.gr-audio {
    background: #141b26 !important;
    border-radius: 12px !important;
}

/* Dropdowns */
.gr-dropdown, select {
    background: #141b26 !important;
}

/* Accordion */
.gr-accordion {
    background: #0d1117 !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 12px !important;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #060810; }
::-webkit-scrollbar-thumb { background: #1e2836; border-radius: 3px; }
"""


HEADER_HTML = """
<div style="
    background: linear-gradient(160deg, #0d1117, #060810);
    border: 1px solid rgba(0,229,255,0.15);
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 16px;
">
    <div>
        <div style="font-size: 32px; font-weight: 800; color: #e8eaf0; letter-spacing: -1px;">
            Poly<span style="color: #00e5ff;">Vox</span>
        </div>
        <div style="color: #5a6478; font-size: 15px; margin-top: 4px;">
            Multilingual Voice Intelligence · Clone · Translate · Converse
        </div>
    </div>
    <div style="display: flex; gap: 12px; flex-wrap: wrap;">
        <span style="
            padding: 6px 14px; border-radius: 100px;
            background: rgba(0,229,255,0.08); border: 1px solid rgba(0,229,255,0.2);
            color: #00e5ff; font-size: 13px; font-weight: 500;
        ">🤖 Whisper ASR</span>
        <span style="
            padding: 6px 14px; border-radius: 100px;
            background: rgba(124,58,237,0.08); border: 1px solid rgba(124,58,237,0.2);
            color: #a78bfa; font-size: 13px; font-weight: 500;
        ">🌍 NLLB-200</span>
        <span style="
            padding: 6px 14px; border-radius: 100px;
            background: rgba(245,158,11,0.08); border: 1px solid rgba(245,158,11,0.2);
            color: #f59e0b; font-size: 13px; font-weight: 500;
        ">🎙 XTTS-v2</span>
    </div>
</div>
"""


def build_app() -> gr.Blocks:
    from app.pages.voice_clone import build_voice_clone_tab
    from app.pages.translate import build_translate_tab
    from app.pages.live_meet import build_live_meet_tab

    with gr.Blocks(
        title="PolyVox — Multilingual Voice Intelligence",
        css=CUSTOM_CSS,
        theme=gr.themes.Base(
            primary_hue=gr.themes.colors.cyan,
            neutral_hue=gr.themes.colors.slate,
        ).set(
            body_background_fill="#060810",
            body_text_color="#e8eaf0",
            block_background_fill="#0d1117",
            block_border_color="rgba(255,255,255,0.07)",
        ),
    ) as demo:

        gr.HTML(HEADER_HTML)

        with gr.Tabs():
            build_voice_clone_tab()
            build_translate_tab()
            build_live_meet_tab()

            # ─── About Tab ──────────────────────────────────────────────
            with gr.Tab("ℹ️ About", id="about"):
                gr.Markdown("""
                ## About PolyVox

                **PolyVox** is an open-source, enterprise-ready multilingual voice translation platform
                built entirely on free, local AI models — no API keys required.

                ### 🔧 Models Used (all free & open-source)
                | Component | Model | License |
                |-----------|-------|---------|
                | Speech Recognition | `openai/whisper-large-v3` | MIT |
                | Translation | `facebook/nllb-200-distilled-600M` | CC-BY-NC-4.0 |
                | Voice Synthesis | `coqui/XTTS-v2` | CPML |
                | Voice Activity | `silero-vad` | MIT |

                ### 🏗 How the Live Meet Works
                1. Both parties join a room (6-char code)
                2. Each sets their language & optional voice profile
                3. When Person A speaks: audio → Whisper ASR → NLLB translation → XTTS synthesis
                4. Person B receives: translated audio in Person A's cloned voice
                5. Vice versa for Person B → Person A
                6. Each person hears the other **in their language, in the other's voice**

                ### 📡 Real-Time Architecture
                ```
                Browser Mic → WebSocket → Signaling Server → ASR → NMT → TTS → WebSocket → Browser Speaker
                ```
                Latency depends on hardware:
                - GPU (RTX 3090): ~0.8–1.5s
                - CPU (modern): ~3–6s
                - GPU (A100): ~0.3–0.5s

                ### 🔗 Links
                - [GitHub](https://github.com/your-org/polyvox)
                - [API Docs](docs/API.md)
                - [Report Issues](https://github.com/your-org/polyvox/issues)
                """)

    return demo


def start_signaling_server_thread():
    """Start the WebSocket signaling server in a background thread."""
    def run():
        try:
            from services.webrtc.signaling import start_signaling_server
            asyncio.run(start_signaling_server())
        except Exception as e:
            logger.error(f"Signaling server error: {e}")

    thread = threading.Thread(target=run, daemon=True, name="SignalingServer")
    thread.start()
    logger.info(f"WebSocket signaling server started on port {SIGNALING_PORT}")
    return thread


def main():
    parser = argparse.ArgumentParser(description="PolyVox — Multilingual Voice Intelligence")
    parser.add_argument("--share", action="store_true", help="Create public Gradio share URL")
    parser.add_argument("--port", type=int, default=GRADIO_PORT, help="Gradio port")
    parser.add_argument("--no-signaling", action="store_true", help="Skip signaling server")
    parser.add_argument(
        "--whisper",
        default=None,
        choices=["tiny", "base", "small", "medium", "large-v3"],
        help="Whisper model size override",
    )
    args = parser.parse_args()

    # Apply overrides
    if args.whisper:
        import config
        config.WHISPER_MODEL = args.whisper
        logger.info(f"Whisper model overridden: {args.whisper}")

    # Start signaling server
    if not args.no_signaling:
        start_signaling_server_thread()

    logger.info("Building Gradio app...")
    demo = build_app()

    logger.info(f"Launching PolyVox on http://localhost:{args.port}")
    logger.info("Models will load on first use (lazy loading)")

    demo.launch(
        server_name=GRADIO_HOST,
        server_port=args.port,
        share=args.share or GRADIO_SHARE,
        favicon_path=None,
        show_api=False,
        quiet=False,
    )


if __name__ == "__main__":
    main()
