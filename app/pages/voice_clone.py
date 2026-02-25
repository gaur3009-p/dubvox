"""
app/pages/voice_clone.py
─────────────────────────
Gradio tab for Voice Cloning functionality.
Upload audio → save as named voice profile → use in other tabs.
"""

import gradio as gr
import os
import tempfile
from pathlib import Path
from loguru import logger

from core.voice_clone.clone_manager import VoiceCloneManager
from utils.audio import get_audio_duration, is_valid_audio_file

clone_mgr = VoiceCloneManager()


def create_voice_profile(
    name: str,
    audio_file,
    progress=gr.Progress(),
) -> tuple:
    """
    Gradio handler: create a voice profile from uploaded audio.
    Returns: (status_message, profile_list_update)
    """
    if not name or not name.strip():
        return gr.update(value="❌ Please enter a profile name."), gr.update()

    if audio_file is None:
        return gr.update(value="❌ Please upload an audio file."), gr.update()

    name = name.strip()
    progress(0.1, desc="Validating audio...")

    valid, msg = is_valid_audio_file(audio_file)
    if not valid:
        return gr.update(value=f"❌ {msg}"), gr.update()

    duration = get_audio_duration(audio_file)
    progress(0.3, desc="Processing audio...")

    try:
        profile = clone_mgr.create_profile(name=name, audio_path=audio_file, override=True)
        progress(1.0, desc="Done!")

        quality = "⭐⭐⭐ Excellent" if duration >= 30 else \
                  "⭐⭐ Good" if duration >= 15 else \
                  "⭐ Minimal (30s+ recommended for best quality)"

        status = (
            f"✅ Voice profile **'{name}'** created successfully!\n\n"
            f"📊 Duration: {duration:.1f}s · Quality: {quality}"
        )
        profiles = clone_mgr.list_profiles()
        return (
            gr.update(value=status),
            gr.update(choices=profiles, value=profiles[-1] if profiles else None),
        )
    except Exception as e:
        logger.error(f"Profile creation error: {e}")
        return gr.update(value=f"❌ Error: {e}"), gr.update()


def delete_profile(name: str) -> tuple:
    if not name:
        return gr.update(value="❌ Select a profile to delete."), gr.update()
    success = clone_mgr.delete_profile(name)
    if success:
        profiles = clone_mgr.list_profiles()
        return (
            gr.update(value=f"✅ Deleted profile '{name}'"),
            gr.update(choices=profiles, value=profiles[0] if profiles else None),
        )
    return gr.update(value=f"❌ Profile '{name}' not found."), gr.update()


def preview_voice(name: str, text: str) -> tuple:
    """Generate a short voice preview using XTTS."""
    if not name:
        return None, gr.update(value="❌ Select a profile first.")
    if not text.strip():
        text = "Hello! This is a preview of my cloned voice. How does it sound?"

    try:
        from core.tts.xtts_engine import XTTSEngine
        speaker_wav = clone_mgr.get_audio_path(name)
        if not speaker_wav:
            return None, gr.update(value="❌ Profile audio not found.")

        tts = XTTSEngine.get_instance()
        audio, sr = tts.synthesize(text=text[:200], language="English", speaker_wav=speaker_wav)

        import soundfile as sf
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, audio, sr)
            return f.name, gr.update(value="✅ Preview generated!")
    except Exception as e:
        logger.error(f"Preview error: {e}")
        return None, gr.update(value=f"❌ Preview error: {e}")


def build_voice_clone_tab() -> gr.Tab:
    with gr.Tab("🎙 Voice Clone", id="voice_clone") as tab:
        gr.Markdown("""
        ## Voice Cloning
        Record or upload audio of any voice to create a reusable voice profile.
        This profile will be used to synthesize speech in that voice across all languages.

        > **Tips for best quality:**
        > - Use 30+ seconds of clear, noise-free speech
        > - Single speaker only, no background music
        > - Use WAV or high-quality MP3
        """)

        with gr.Row():
            with gr.Column(scale=3):
                with gr.Group():
                    gr.Markdown("### Create New Profile")
                    profile_name_input = gr.Textbox(
                        label="Profile Name",
                        placeholder="e.g. Alice, My Voice, CEO Voice...",
                        max_lines=1,
                    )
                    audio_upload = gr.Audio(
                        label="Reference Audio (30s+ recommended)",
                        sources=["upload", "microphone"],
                        type="filepath",
                    )
                    create_btn = gr.Button("🎙 Create Voice Profile", variant="primary", size="lg")
                    create_status = gr.Markdown("")

            with gr.Column(scale=2):
                with gr.Group():
                    gr.Markdown("### Saved Profiles")
                    profiles_list = gr.Dropdown(
                        label="Voice Profiles",
                        choices=clone_mgr.list_profiles(),
                        interactive=True,
                    )
                    with gr.Row():
                        refresh_btn = gr.Button("🔄 Refresh", size="sm")
                        delete_btn = gr.Button("🗑 Delete", size="sm", variant="stop")
                    delete_status = gr.Markdown("")

                with gr.Group():
                    gr.Markdown("### Preview Voice")
                    preview_text = gr.Textbox(
                        label="Preview Text (English)",
                        value="Hello! This is how my cloned voice sounds.",
                        lines=2,
                    )
                    preview_btn = gr.Button("▶ Generate Preview", variant="secondary")
                    preview_audio = gr.Audio(label="Preview Output", interactive=False)
                    preview_status = gr.Markdown("")

        # Event handlers
        create_btn.click(
            fn=create_voice_profile,
            inputs=[profile_name_input, audio_upload],
            outputs=[create_status, profiles_list],
        )
        delete_btn.click(
            fn=delete_profile,
            inputs=[profiles_list],
            outputs=[delete_status, profiles_list],
        )
        refresh_btn.click(
            fn=lambda: gr.update(choices=clone_mgr.list_profiles()),
            outputs=[profiles_list],
        )
        preview_btn.click(
            fn=preview_voice,
            inputs=[profiles_list, preview_text],
            outputs=[preview_audio, preview_status],
        )

    return tab
