"""
app/pages/translate.py
───────────────────────
Gradio tab for audio/text translation with voice cloning.
Supports: audio file input, microphone input, text input.
"""

import gradio as gr
import tempfile
import os
import numpy as np
from loguru import logger

from config import SUPPORTED_LANGUAGES
from core.voice_clone.clone_manager import VoiceCloneManager

clone_mgr = VoiceCloneManager()
LANGUAGE_NAMES = list(SUPPORTED_LANGUAGES.keys())


def translate_audio(
    audio_file,
    source_lang: str,
    target_lang: str,
    voice_profile: str,
    progress=gr.Progress(),
) -> tuple:
    """
    Gradio handler: transcribe audio → translate → synthesize in cloned voice.
    Returns: (original_text, translated_text, output_audio, status)
    """
    if audio_file is None:
        return "", "", None, "❌ Please upload or record audio."

    progress(0.1, desc="Loading models...")

    try:
        from core.asr.whisper_engine import WhisperEngine
        from core.translation.nllb_engine import NLLBEngine
        from core.tts.xtts_engine import XTTSEngine

        asr = WhisperEngine.get_instance()
        nmt = NLLBEngine.get_instance()
        tts = XTTSEngine.get_instance()

        # 1. ASR
        progress(0.3, desc="Transcribing speech...")
        src_whisper = SUPPORTED_LANGUAGES.get(source_lang, {}).get("whisper")
        asr_result = asr.transcribe_file(audio_file, language=src_whisper)
        original_text = asr_result.get("text", "")
        detected_lang = asr_result.get("language", "?")

        if not original_text.strip():
            return "", "", None, "❌ No speech detected. Please check the audio."

        # 2. Translation
        progress(0.6, desc="Translating...")
        if source_lang == target_lang:
            translated_text = original_text
        else:
            translated_text = nmt.translate_by_language_name(
                original_text, source_lang, target_lang
            )

        # 3. TTS synthesis
        progress(0.8, desc="Synthesizing voice...")

        # Get speaker reference
        speaker_wav = None
        if voice_profile:
            speaker_wav = clone_mgr.get_audio_path(voice_profile)

        if not speaker_wav:
            return (
                original_text, translated_text, None,
                f"⚠️ Translation done but no voice profile selected.\n\n"
                f"**Original ({source_lang}):** {original_text}\n\n"
                f"**Translated ({target_lang}):** {translated_text}"
            )

        audio, sr = tts.synthesize(
            text=translated_text,
            language=target_lang,
            speaker_wav=speaker_wav,
        )

        # Save output
        import soundfile as sf
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, audio, sr)
            output_path = f.name

        progress(1.0, desc="Done!")

        status = (
            f"✅ Translation complete!\n\n"
            f"🔍 Auto-detected: **{detected_lang}** → Requested: **{source_lang}**\n"
            f"🎯 Target: **{target_lang}**\n"
            f"🎙 Voice: **{voice_profile}**"
        )
        return original_text, translated_text, output_path, status

    except Exception as e:
        logger.error(f"Translation pipeline error: {e}")
        return "", "", None, f"❌ Error: {e}"


def translate_text_to_speech(
    text: str,
    target_lang: str,
    voice_profile: str,
    progress=gr.Progress(),
) -> tuple:
    """
    Gradio handler: text → translate from English → synthesize.
    """
    if not text.strip():
        return None, "❌ Please enter some text."
    if not voice_profile:
        return None, "❌ Please select a voice profile."

    try:
        from core.tts.xtts_engine import XTTSEngine
        tts = XTTSEngine.get_instance()

        progress(0.5, desc="Synthesizing...")
        speaker_wav = clone_mgr.get_audio_path(voice_profile)
        if not speaker_wav:
            return None, "❌ Voice profile audio not found."

        audio, sr = tts.synthesize(text=text, language=target_lang, speaker_wav=speaker_wav)

        import soundfile as sf
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, audio, sr)

        progress(1.0, desc="Done!")
        return f.name, f"✅ Synthesized in **{target_lang}** using **{voice_profile}** voice"

    except Exception as e:
        logger.error(f"TTS error: {e}")
        return None, f"❌ Error: {e}"


def build_translate_tab() -> gr.Tab:
    with gr.Tab("🌍 Translate & Speak", id="translate") as tab:
        gr.Markdown("""
        ## Translation + Voice Synthesis
        Upload audio or type text, select languages, and get it back in a cloned voice.
        """)

        with gr.Tabs():
            # ─── Audio Translation Tab ────────────────────────────────────
            with gr.TabItem("🎤 Audio → Translated Speech"):
                with gr.Row():
                    with gr.Column():
                        audio_input = gr.Audio(
                            label="Input Audio",
                            sources=["upload", "microphone"],
                            type="filepath",
                        )
                        with gr.Row():
                            source_lang_dd = gr.Dropdown(
                                label="Source Language",
                                choices=LANGUAGE_NAMES,
                                value="English",
                            )
                            target_lang_dd = gr.Dropdown(
                                label="Target Language",
                                choices=LANGUAGE_NAMES,
                                value="French",
                            )
                        voice_dd = gr.Dropdown(
                            label="Output Voice (Clone Profile)",
                            choices=clone_mgr.list_profiles(),
                            info="Select a cloned voice profile for output",
                        )
                        translate_btn = gr.Button(
                            "🔄 Transcribe → Translate → Speak",
                            variant="primary",
                            size="lg",
                        )

                    with gr.Column():
                        original_text_out = gr.Textbox(
                            label="Original Transcript",
                            lines=4,
                            interactive=False,
                        )
                        translated_text_out = gr.Textbox(
                            label="Translated Text",
                            lines=4,
                            interactive=False,
                        )
                        output_audio = gr.Audio(
                            label="Translated Speech (Cloned Voice)",
                            interactive=False,
                        )
                        status_out = gr.Markdown("")

                translate_btn.click(
                    fn=translate_audio,
                    inputs=[audio_input, source_lang_dd, target_lang_dd, voice_dd],
                    outputs=[original_text_out, translated_text_out, output_audio, status_out],
                )

            # ─── Text-to-Speech Tab ───────────────────────────────────────
            with gr.TabItem("✍️ Text → Cloned Voice"):
                with gr.Row():
                    with gr.Column():
                        tts_text_input = gr.Textbox(
                            label="Text to Speak",
                            placeholder="Enter text in any language...",
                            lines=5,
                        )
                        tts_lang_dd = gr.Dropdown(
                            label="Language",
                            choices=LANGUAGE_NAMES,
                            value="English",
                        )
                        tts_voice_dd = gr.Dropdown(
                            label="Voice Profile",
                            choices=clone_mgr.list_profiles(),
                        )
                        tts_btn = gr.Button("🔊 Synthesize", variant="primary")

                    with gr.Column():
                        tts_audio_out = gr.Audio(
                            label="Synthesized Audio",
                            interactive=False,
                        )
                        tts_status = gr.Markdown("")

                tts_btn.click(
                    fn=translate_text_to_speech,
                    inputs=[tts_text_input, tts_lang_dd, tts_voice_dd],
                    outputs=[tts_audio_out, tts_status],
                )

    return tab
