"""
app/pages/live_meet.py
───────────────────────
Gradio tab for the Live Meet feature.
Google Meet-style interface for real-time multilingual conversation.

How it works:
  1. User creates or joins a room with a 6-char code
  2. Sets their name, language, and optionally a voice profile
  3. Speaks into microphone → audio is sent to server via WebSocket
  4. Server runs ASR → Translation → TTS pipeline
  5. Other participants receive translated audio in the speaker's voice
  6. Each person hears everyone else in their OWN language, in the speaker's voice

Architecture note:
  - Gradio tab handles the UI and mic streaming
  - Actual real-time pipeline goes through the WebSocket signaling server
  - For demo purposes, we also provide a "Process Audio Clip" button
    that runs the pipeline synchronously (no WebSocket needed)
"""

import gradio as gr
import uuid
import json
import base64
import tempfile
import os
import numpy as np
from loguru import logger

from config import SUPPORTED_LANGUAGES, SIGNALING_PORT
from core.voice_clone.clone_manager import VoiceCloneManager
from services.session.room_manager import room_manager

clone_mgr = VoiceCloneManager()
LANGUAGE_NAMES = list(SUPPORTED_LANGUAGES.keys())


def create_room(user_name: str, user_language: str, voice_profile: str) -> tuple:
    """Create a new room and return the room code + status."""
    if not user_name.strip():
        return "", gr.update(value="❌ Please enter your name."), gr.update(visible=False)

    user_id = str(uuid.uuid4())[:8]
    room = room_manager.create_room(host_id=user_id)

    status = (
        f"✅ Room **{room.room_code}** created!\n\n"
        f"Share this code with others to join.\n"
        f"You are the host as **{user_name}** ({user_language})"
    )
    return room.room_code, gr.update(value=status), gr.update(visible=True)


def join_room(
    room_code: str,
    user_name: str,
    user_language: str,
    voice_profile: str,
) -> tuple:
    """Join an existing room."""
    if not room_code.strip():
        return gr.update(value="❌ Enter a room code."), gr.update(visible=False), "[]"
    if not user_name.strip():
        return gr.update(value="❌ Enter your name."), gr.update(visible=False), "[]"

    user_id = str(uuid.uuid4())[:8]

    try:
        participant = room_manager.join_room(
            code=room_code.strip().upper(),
            user_id=user_id,
            display_name=user_name,
            language=user_language,
            voice_profile=voice_profile or None,
        )
        room = room_manager.get_room(room_code.upper())
        participants = [
            {"name": p.display_name, "language": p.language}
            for p in room.participants.values()
        ]
        status = (
            f"✅ Joined room **{room_code.upper()}** as **{user_name}** ({user_language})\n\n"
            f"**Participants:** {', '.join(p['name'] for p in participants)}"
        )
        return (
            gr.update(value=status),
            gr.update(visible=True),
            json.dumps(participants),
        )
    except ValueError as e:
        return gr.update(value=f"❌ {e}"), gr.update(visible=False), "[]"


def process_live_audio_clip(
    audio_file,
    my_language: str,
    target_language: str,
    voice_profile: str,
    progress=gr.Progress(),
) -> tuple:
    """
    Demo mode: process one audio clip through the full pipeline.
    Useful for testing without WebSocket connection.
    Returns: (original_text, translated_text, output_audio, latency_info)
    """
    if audio_file is None:
        return "", "", None, "❌ Please upload or record audio."
    if not voice_profile:
        return "", "", None, "❌ Please select a voice profile for output."

    import time
    t0 = time.perf_counter()

    try:
        from core.asr.whisper_engine import WhisperEngine
        from core.translation.nllb_engine import NLLBEngine
        from core.tts.xtts_engine import XTTSEngine

        asr = WhisperEngine.get_instance()
        nmt = NLLBEngine.get_instance()
        tts = XTTSEngine.get_instance()

        progress(0.2, desc="Transcribing...")
        t1 = time.perf_counter()
        src_whisper = SUPPORTED_LANGUAGES.get(my_language, {}).get("whisper")
        asr_result = asr.transcribe_file(audio_file, language=src_whisper)
        original_text = asr_result.get("text", "")
        asr_time = time.perf_counter() - t1

        if not original_text.strip():
            return "", "", None, "❌ No speech detected."

        progress(0.5, desc="Translating...")
        t2 = time.perf_counter()
        if my_language == target_language:
            translated_text = original_text
        else:
            translated_text = nmt.translate_by_language_name(
                original_text, my_language, target_language
            )
        nmt_time = time.perf_counter() - t2

        progress(0.8, desc="Synthesizing voice...")
        t3 = time.perf_counter()
        speaker_wav = clone_mgr.get_audio_path(voice_profile)
        if not speaker_wav:
            return original_text, translated_text, None, "⚠️ Voice profile audio not found."

        audio, sr = tts.synthesize(
            text=translated_text,
            language=target_language,
            speaker_wav=speaker_wav,
        )
        tts_time = time.perf_counter() - t3

        import soundfile as sf
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, audio, sr)
            out_path = f.name

        total_time = time.perf_counter() - t0
        progress(1.0, desc="Done!")

        latency_info = (
            f"⚡ **Pipeline Latency**\n\n"
            f"- ASR (Whisper): `{asr_time:.2f}s`\n"
            f"- NMT (NLLB-200): `{nmt_time:.2f}s`\n"
            f"- TTS (XTTS-v2): `{tts_time:.2f}s`\n"
            f"- **Total: `{total_time:.2f}s`**"
        )
        return original_text, translated_text, out_path, latency_info

    except Exception as e:
        logger.error(f"Live pipeline error: {e}")
        return "", "", None, f"❌ Error: {e}"


def get_participants_html(participants_json: str) -> str:
    try:
        participants = json.loads(participants_json)
    except Exception:
        participants = []

    if not participants:
        return "<p style='color: #888; font-size: 14px;'>No participants yet</p>"

    colors = ["#00e5ff", "#a78bfa", "#f59e0b", "#22c55e", "#f43f5e"]
    html = "<div style='display: flex; flex-wrap: wrap; gap: 12px;'>"
    for i, p in enumerate(participants):
        color = colors[i % len(colors)]
        initial = p["name"][0].upper() if p["name"] else "?"
        html += f"""
        <div style='background: #141b26; border: 1px solid #ffffff12; border-radius: 12px;
                    padding: 12px 16px; display: flex; align-items: center; gap: 10px;'>
            <div style='width: 36px; height: 36px; border-radius: 50%; background: {color}22;
                        border: 2px solid {color}66; display: flex; align-items: center;
                        justify-content: center; font-weight: 700; color: {color}; font-size: 16px;'>
                {initial}
            </div>
            <div>
                <div style='font-weight: 600; font-size: 14px;'>{p["name"]}</div>
                <div style='font-size: 12px; color: #5a6478;'>{p["language"]}</div>
            </div>
        </div>"""
    html += "</div>"
    return html


def build_live_meet_tab() -> gr.Tab:
    with gr.Tab("📞 Live Meet", id="live_meet") as tab:
        gr.Markdown("""
        ## Live Multilingual Meeting
        Have a real conversation with someone who speaks a different language.
        Each of you hears the other in **your own language**, in **their voice**.

        > 🔌 **Real-time mode** requires the WebSocket server (auto-started with `app.py`)
        > 🧪 **Demo mode** below lets you test the full pipeline with a single audio clip
        """)

        participants_state = gr.State("[]")

        with gr.Row():
            # ─── Left: Room Setup ──────────────────────────────────────────
            with gr.Column(scale=2):
                with gr.Group():
                    gr.Markdown("### 👤 Your Settings")
                    my_name = gr.Textbox(
                        label="Your Name",
                        placeholder="Enter your display name...",
                        max_lines=1,
                    )
                    my_language = gr.Dropdown(
                        label="Your Language (what you speak)",
                        choices=LANGUAGE_NAMES,
                        value="English",
                    )
                    my_voice = gr.Dropdown(
                        label="Your Voice Profile (optional — for others to hear)",
                        choices=clone_mgr.list_profiles(),
                        info="Others will hear you in this cloned voice",
                    )

                with gr.Group():
                    gr.Markdown("### 🚪 Room")
                    room_code_display = gr.Textbox(
                        label="Room Code",
                        placeholder="Will appear after creating a room...",
                        interactive=True,
                    )
                    with gr.Row():
                        create_btn = gr.Button("➕ Create Room", variant="primary")
                        join_btn = gr.Button("🔗 Join Room", variant="secondary")

                    room_status = gr.Markdown("")

            # ─── Right: Participants ───────────────────────────────────────
            with gr.Column(scale=3):
                with gr.Group():
                    gr.Markdown("### 👥 Participants")
                    participants_display = gr.HTML(
                        value="<p style='color: #888; font-size: 14px;'>Create or join a room to see participants</p>"
                    )

                # WebSocket connection info
                with gr.Group():
                    gr.Markdown("### 🔌 Real-Time Connection")
                    ws_info = gr.Markdown(
                        f"> WebSocket server: `ws://localhost:{SIGNALING_PORT}`\n\n"
                        "Integrate with any WebRTC-capable frontend using the signaling protocol "
                        "documented in `services/webrtc/signaling.py` and `docs/API.md`."
                    )

        # ─── Demo / Test Section ──────────────────────────────────────────────
        with gr.Group(visible=True) as demo_section:
            gr.Markdown("---")
            gr.Markdown("""
            ### 🧪 Pipeline Demo Mode
            Test the full ASR → NMT → TTS pipeline with a single audio recording.
            This simulates what happens during a live call for each spoken utterance.
            """)

            with gr.Row():
                with gr.Column():
                    demo_audio = gr.Audio(
                        label="Speak (or upload audio clip)",
                        sources=["microphone", "upload"],
                        type="filepath",
                    )
                    with gr.Row():
                        demo_src_lang = gr.Dropdown(
                            label="I'm speaking in",
                            choices=LANGUAGE_NAMES,
                            value="English",
                        )
                        demo_tgt_lang = gr.Dropdown(
                            label="Translate to",
                            choices=LANGUAGE_NAMES,
                            value="French",
                        )
                    demo_voice = gr.Dropdown(
                        label="Output Voice Profile",
                        choices=clone_mgr.list_profiles(),
                        info="The translated audio will be in this voice",
                    )
                    demo_btn = gr.Button(
                        "▶ Process (ASR → Translate → Speak)",
                        variant="primary",
                        size="lg",
                    )

                with gr.Column():
                    demo_original = gr.Textbox(
                        label="Transcribed Original",
                        lines=3,
                        interactive=False,
                    )
                    demo_translated = gr.Textbox(
                        label="Translated Text",
                        lines=3,
                        interactive=False,
                    )
                    demo_output_audio = gr.Audio(
                        label="Translated Audio (Cloned Voice)",
                        interactive=False,
                    )
                    demo_latency = gr.Markdown("")

        # ─── JavaScript WebRTC Client Note ────────────────────────────────────
        with gr.Accordion("📖 How to Integrate Real-Time (WebSocket Protocol)", open=False):
            gr.Code(
                value="""// JavaScript WebSocket Client Example
// Connect to the PolyVox signaling server

const ws = new WebSocket('ws://localhost:8765');
const userId = crypto.randomUUID().slice(0, 8);

// 1. Join a room
ws.onopen = () => {
  ws.send(JSON.stringify({
    type: 'join',
    room: 'ABC123',
    user_id: userId,
    name: 'Alice',
    language: 'Hindi',
    voice_profile: 'alice_voice',  // optional
  }));
};

// 2. Receive messages
ws.onmessage = (event) => {
  const msg = JSON.parse(event.data);
  
  if (msg.type === 'joined') {
    console.log('Joined room:', msg.room);
    console.log('Participants:', msg.participants);
  }
  
  if (msg.type === 'audio') {
    // Someone spoke — play their translated audio
    const audioBytes = atob(msg.data);
    const audioBlob = new Blob([...audioBytes].map(c => c.charCodeAt(0)), { type: 'audio/wav' });
    const audioUrl = URL.createObjectURL(audioBlob);
    new Audio(audioUrl).play();
    
    console.log(`${msg.from_name} said: "${msg.original}"`);
    console.log(`Translated: "${msg.translated}"`);
  }
};

// 3. Send your audio (capture from microphone via MediaRecorder)
function sendAudioChunk(wavBytes) {
  const b64 = btoa(String.fromCharCode(...new Uint8Array(wavBytes)));
  ws.send(JSON.stringify({
    type: 'audio',
    room: 'ABC123',
    user_id: userId,
    data: b64,
  }));
}

// 4. Leave room
function leaveRoom() {
  ws.send(JSON.stringify({ type: 'leave', room: 'ABC123', user_id: userId }));
  ws.close();
}
""",
                language="javascript",
                label="WebSocket Client Example",
            )

        # ─── Event Handlers ───────────────────────────────────────────────────
        create_btn.click(
            fn=create_room,
            inputs=[my_name, my_language, my_voice],
            outputs=[room_code_display, room_status, demo_section],
        )
        join_btn.click(
            fn=join_room,
            inputs=[room_code_display, my_name, my_language, my_voice],
            outputs=[room_status, demo_section, participants_state],
        )
        participants_state.change(
            fn=get_participants_html,
            inputs=[participants_state],
            outputs=[participants_display],
        )
        demo_btn.click(
            fn=process_live_audio_clip,
            inputs=[demo_audio, demo_src_lang, demo_tgt_lang, demo_voice],
            outputs=[demo_original, demo_translated, demo_output_audio, demo_latency],
        )

    return tab
