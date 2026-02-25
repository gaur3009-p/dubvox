"""
services/webrtc/signaling.py
──────────────────────────────
WebSocket signaling server for the Live Meet feature.
Handles room join/leave, translated audio relay between participants.
Runs as a separate asyncio server alongside Gradio.

Protocol:
  Client → Server messages:
    { "type": "join", "room": "ABC123", "user_id": "...", "name": "...", "language": "...", "voice_profile": "..." }
    { "type": "audio", "room": "ABC123", "user_id": "...", "data": "<base64 wav>" }
    { "type": "leave", "room": "ABC123", "user_id": "..." }
    { "type": "ping" }

  Server → Client messages:
    { "type": "joined", "room": "ABC123", "participants": [...] }
    { "type": "participant_joined", "user_id": "...", "name": "...", "language": "..." }
    { "type": "participant_left", "user_id": "...", "name": "..." }
    { "type": "audio", "from": "...", "from_name": "...", "data": "<base64 wav>", "original": "...", "translated": "..." }
    { "type": "transcript", "from": "...", "original": "...", "translated": "..." }
    { "type": "error", "message": "..." }
    { "type": "pong" }
"""

import asyncio
import json
import base64
import uuid
import numpy as np
from typing import Optional
from loguru import logger

try:
    import websockets
    WEBSOCKETS_AVAILABLE = True
except ImportError:
    WEBSOCKETS_AVAILABLE = False

from services.session.room_manager import room_manager, Participant
from services.streaming.stream_processor import StreamProcessor
from config import SIGNALING_PORT, SIGNALING_HOST


# Active websocket connections: user_id -> websocket
_connections: dict = {}
# Active stream processors: user_id -> StreamProcessor
_processors: dict = {}


async def _send(websocket, message: dict):
    try:
        await websocket.send(json.dumps(message))
    except Exception as e:
        logger.warning(f"Send error: {e}")


async def _broadcast_to_room(room_code: str, message: dict, exclude_user_id: Optional[str] = None):
    room = room_manager.get_room(room_code)
    if not room:
        return
    for uid, participant in list(room.participants.items()):
        if uid == exclude_user_id:
            continue
        ws = _connections.get(uid)
        if ws:
            await _send(ws, message)


async def _handle_join(websocket, data: dict):
    room_code = data.get("room", "").upper().strip()
    user_id = data.get("user_id") or str(uuid.uuid4())
    display_name = data.get("name", "Anonymous")
    language = data.get("language", "English")
    voice_profile = data.get("voice_profile")

    _connections[user_id] = websocket

    try:
        from core.voice_clone.clone_manager import VoiceCloneManager
        clone_mgr = VoiceCloneManager()
        speaker_wav = None

        if voice_profile:
            speaker_wav = clone_mgr.get_audio_path(voice_profile)

        if not speaker_wav:
            # Use default reference audio if no clone provided
            from config import STATIC_DIR
            default_wav = STATIC_DIR / "default_voice.wav"
            if default_wav.exists():
                speaker_wav = str(default_wav)

        participant = room_manager.join_room(
            code=room_code,
            user_id=user_id,
            display_name=display_name,
            language=language,
            voice_profile=voice_profile,
        )

        room = room_manager.get_room(room_code)
        participants_info = [
            {
                "user_id": uid,
                "name": p.display_name,
                "language": p.language,
            }
            for uid, p in room.participants.items()
        ]

        await _send(websocket, {
            "type": "joined",
            "room": room_code,
            "user_id": user_id,
            "participants": participants_info,
        })

        # Notify others
        await _broadcast_to_room(room_code, {
            "type": "participant_joined",
            "user_id": user_id,
            "name": display_name,
            "language": language,
        }, exclude_user_id=user_id)

        logger.info(f"[{room_code}] {display_name} joined (ws)")

    except ValueError as e:
        await _send(websocket, {"type": "error", "message": str(e)})
        _connections.pop(user_id, None)


async def _handle_audio(websocket, data: dict):
    """
    Receive audio from a participant, run translation pipeline,
    and broadcast translated audio to all other participants.
    """
    room_code = data.get("room", "").upper()
    user_id = data.get("user_id")
    audio_b64 = data.get("data")

    if not all([room_code, user_id, audio_b64]):
        return

    room = room_manager.get_room(room_code)
    if not room or user_id not in room.participants:
        return

    sender: Participant = room.participants[user_id]
    others = room_manager.get_other_participants(room_code, user_id)

    if not others:
        return

    try:
        # Decode audio
        audio_bytes = base64.b64decode(audio_b64)
        import io, soundfile as sf
        audio_array, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        if audio_array.ndim > 1:
            audio_array = audio_array.mean(axis=-1)

        from core.asr.whisper_engine import WhisperEngine
        from core.translation.nllb_engine import NLLBEngine
        from core.tts.xtts_engine import XTTSEngine
        from config import SUPPORTED_LANGUAGES

        asr = WhisperEngine.get_instance()
        nmt = NLLBEngine.get_instance()
        tts = XTTSEngine.get_instance()

        src_whisper = SUPPORTED_LANGUAGES.get(sender.language, {}).get("whisper")
        asr_result = asr.transcribe(audio_array, language=src_whisper)
        original_text = asr_result.get("text", "")

        if not original_text.strip():
            return

        from core.voice_clone.clone_manager import VoiceCloneManager
        from config import STATIC_DIR
        clone_mgr = VoiceCloneManager()

        # For each recipient, translate into THEIR language using SENDER's voice
        for recipient in others:
            target_lang = recipient.language
            ws = _connections.get(recipient.user_id)
            if not ws:
                continue

            try:
                # Translate text
                if sender.language == target_lang:
                    translated_text = original_text
                else:
                    translated_text = nmt.translate_by_language_name(
                        original_text, sender.language, target_lang
                    )

                # Get sender's voice (clone if available, else default)
                speaker_wav = None
                if sender.voice_profile:
                    speaker_wav = clone_mgr.get_audio_path(sender.voice_profile)
                if not speaker_wav:
                    default_wav = STATIC_DIR / "default_voice.wav"
                    speaker_wav = str(default_wav) if default_wav.exists() else None

                if speaker_wav:
                    out_bytes = tts.synthesize_to_bytes(
                        text=translated_text,
                        language=target_lang,
                        speaker_wav=speaker_wav,
                    )
                    out_b64 = base64.b64encode(out_bytes).decode()
                else:
                    out_b64 = None

                msg = {
                    "type": "audio",
                    "from": user_id,
                    "from_name": sender.display_name,
                    "original": original_text,
                    "translated": translated_text,
                }
                if out_b64:
                    msg["data"] = out_b64

                await _send(ws, msg)

            except Exception as e:
                logger.error(f"Per-recipient pipeline error for {recipient.user_id}: {e}")

    except Exception as e:
        logger.error(f"Audio handle error from {user_id}: {e}")


async def _handle_leave(websocket, data: dict):
    room_code = data.get("room", "").upper()
    user_id = data.get("user_id")

    if not user_id:
        return

    room = room_manager.get_room(room_code)
    display_name = "Unknown"
    if room and user_id in room.participants:
        display_name = room.participants[user_id].display_name

    room_manager.leave_room(room_code, user_id)
    _connections.pop(user_id, None)

    proc = _processors.pop(user_id, None)
    if proc:
        await proc.stop()

    await _broadcast_to_room(room_code, {
        "type": "participant_left",
        "user_id": user_id,
        "name": display_name,
    })


async def handle_client(websocket, path=None):
    """Main WebSocket handler per connected client."""
    logger.info(f"New WebSocket connection from {websocket.remote_address}")
    try:
        async for raw_msg in websocket:
            try:
                msg = json.loads(raw_msg)
            except json.JSONDecodeError:
                await _send(websocket, {"type": "error", "message": "Invalid JSON"})
                continue

            msg_type = msg.get("type")

            if msg_type == "join":
                await _handle_join(websocket, msg)
            elif msg_type == "audio":
                await _handle_audio(websocket, msg)
            elif msg_type == "leave":
                await _handle_leave(websocket, msg)
            elif msg_type == "ping":
                await _send(websocket, {"type": "pong"})
            else:
                logger.warning(f"Unknown message type: {msg_type}")

    except Exception as e:
        logger.error(f"WebSocket handler error: {e}")
    finally:
        # Clean up if connection drops without explicit leave
        for uid, ws in list(_connections.items()):
            if ws == websocket:
                logger.info(f"Cleaning up disconnected user: {uid}")
                _connections.pop(uid, None)
                break


async def start_signaling_server():
    """Start the WebSocket signaling server."""
    if not WEBSOCKETS_AVAILABLE:
        logger.error("websockets package not installed!")
        return

    logger.info(f"Starting signaling server on ws://{SIGNALING_HOST}:{SIGNALING_PORT}")
    async with websockets.serve(handle_client, SIGNALING_HOST, SIGNALING_PORT):
        await asyncio.Future()  # Run forever
