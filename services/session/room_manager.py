"""
services/session/room_manager.py
──────────────────────────────────
Room management for live multilingual conversations.
Handles room creation, participant join/leave, and per-participant state.
"""

import random
import string
import asyncio
from datetime import datetime, timedelta
from typing import Optional, Callable
from dataclasses import dataclass, field
from loguru import logger

from config import (
    MAX_ROOM_PARTICIPANTS, MAX_ROOM_DURATION_MINUTES, ROOM_CODE_LENGTH
)


@dataclass
class Participant:
    user_id: str
    display_name: str
    language: str          # Their spoken language name (e.g. "Hindi")
    voice_profile: Optional[str] = None  # Clone profile name
    is_muted: bool = False
    joined_at: datetime = field(default_factory=datetime.utcnow)
    send_audio_cb: Optional[Callable] = None  # Callback to send audio to this participant


@dataclass
class Room:
    room_code: str
    created_at: datetime = field(default_factory=datetime.utcnow)
    participants: dict = field(default_factory=dict)  # user_id -> Participant
    is_active: bool = True
    host_id: Optional[str] = None

    @property
    def participant_count(self) -> int:
        return len(self.participants)

    @property
    def is_expired(self) -> bool:
        age = datetime.utcnow() - self.created_at
        return age > timedelta(minutes=MAX_ROOM_DURATION_MINUTES)


class RoomManager:
    """
    In-memory room manager.
    For production, back this with Redis for multi-process support.
    """

    def __init__(self):
        self._rooms: dict[str, Room] = {}
        self._cleanup_task = None

    def _generate_code(self) -> str:
        """Generate a random alphanumeric room code."""
        chars = string.ascii_uppercase + string.digits
        while True:
            code = "".join(random.choices(chars, k=ROOM_CODE_LENGTH))
            if code not in self._rooms:
                return code

    def create_room(self, host_id: str) -> Room:
        """Create a new room and return it."""
        code = self._generate_code()
        room = Room(room_code=code, host_id=host_id)
        self._rooms[code] = room
        logger.info(f"Room created: {code} by {host_id}")
        return room

    def get_room(self, code: str) -> Optional[Room]:
        return self._rooms.get(code.upper())

    def join_room(
        self,
        code: str,
        user_id: str,
        display_name: str,
        language: str,
        voice_profile: Optional[str] = None,
        send_audio_cb: Optional[Callable] = None,
    ) -> Participant:
        """
        Add a participant to a room.

        Returns:
            Participant object

        Raises:
            ValueError on room not found / full / expired
        """
        code = code.upper().strip()
        room = self._rooms.get(code)

        if room is None:
            raise ValueError(f"Room '{code}' not found.")
        if room.is_expired:
            room.is_active = False
            raise ValueError(f"Room '{code}' has expired.")
        if not room.is_active:
            raise ValueError(f"Room '{code}' is no longer active.")
        if room.participant_count >= MAX_ROOM_PARTICIPANTS:
            raise ValueError(f"Room '{code}' is full ({MAX_ROOM_PARTICIPANTS} max).")

        participant = Participant(
            user_id=user_id,
            display_name=display_name,
            language=language,
            voice_profile=voice_profile,
            send_audio_cb=send_audio_cb,
        )
        room.participants[user_id] = participant
        logger.info(f"[{code}] {display_name} ({language}) joined. Count: {room.participant_count}")
        return participant

    def leave_room(self, code: str, user_id: str) -> bool:
        room = self._rooms.get(code)
        if room and user_id in room.participants:
            name = room.participants[user_id].display_name
            del room.participants[user_id]
            logger.info(f"[{code}] {name} left. Count: {room.participant_count}")
            if room.participant_count == 0:
                room.is_active = False
                logger.info(f"[{code}] Room empty, marked inactive")
            return True
        return False

    def get_other_participants(self, code: str, user_id: str) -> list[Participant]:
        """Get all participants in a room except the given user."""
        room = self._rooms.get(code)
        if not room:
            return []
        return [p for uid, p in room.participants.items() if uid != user_id]

    def update_participant(self, code: str, user_id: str, **kwargs):
        room = self._rooms.get(code)
        if room and user_id in room.participants:
            p = room.participants[user_id]
            for k, v in kwargs.items():
                if hasattr(p, k):
                    setattr(p, k, v)

    def list_rooms(self) -> list[dict]:
        return [
            {
                "code": r.room_code,
                "participants": r.participant_count,
                "active": r.is_active,
                "created": r.created_at.isoformat(),
            }
            for r in self._rooms.values()
        ]

    def cleanup_expired(self):
        expired = [code for code, r in self._rooms.items() if r.is_expired]
        for code in expired:
            del self._rooms[code]
            logger.info(f"Cleaned up expired room: {code}")
        return len(expired)


# Global singleton
room_manager = RoomManager()
