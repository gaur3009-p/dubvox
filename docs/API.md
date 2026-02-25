# PolyVox — WebSocket Signaling API Reference

## Connection

```
ws://localhost:8765
```

---

## Client → Server Messages

### `join` — Join a room

```json
{
  "type": "join",
  "room": "ABC123",
  "user_id": "alice-001",
  "name": "Alice",
  "language": "Hindi",
  "voice_profile": "alice_voice"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| room | string | ✅ | 6-char room code |
| user_id | string | ✅ | Unique user identifier |
| name | string | ✅ | Display name |
| language | string | ✅ | Spoken language name (see config.py) |
| voice_profile | string | ❌ | Voice clone profile name |

---

### `audio` — Send audio chunk

```json
{
  "type": "audio",
  "room": "ABC123",
  "user_id": "alice-001",
  "data": "<base64-encoded WAV bytes>"
}
```

Audio should be:
- Format: WAV
- Channels: Mono
- Sample rate: 16000 Hz
- Duration: 0.5–10 seconds per chunk

---

### `leave` — Leave room

```json
{
  "type": "leave",
  "room": "ABC123",
  "user_id": "alice-001"
}
```

---

### `ping` — Keepalive

```json
{ "type": "ping" }
```

---

## Server → Client Messages

### `joined` — Successfully joined

```json
{
  "type": "joined",
  "room": "ABC123",
  "user_id": "alice-001",
  "participants": [
    { "user_id": "bob-002", "name": "Bob", "language": "French" }
  ]
}
```

---

### `participant_joined`

```json
{
  "type": "participant_joined",
  "user_id": "bob-002",
  "name": "Bob",
  "language": "French"
}
```

---

### `participant_left`

```json
{
  "type": "participant_left",
  "user_id": "bob-002",
  "name": "Bob"
}
```

---

### `audio` — Translated audio from another participant

```json
{
  "type": "audio",
  "from": "bob-002",
  "from_name": "Bob",
  "data": "<base64-encoded WAV bytes>",
  "original": "Bonjour, comment ça va?",
  "translated": "Hello, how are you?"
}
```

The `data` field is the translated audio in the **sender's cloned voice**, in the **recipient's language**.

---

### `error`

```json
{
  "type": "error",
  "message": "Room 'ABC123' not found."
}
```

---

### `pong`

```json
{ "type": "pong" }
```

---

## Supported Languages

See `config.py` → `SUPPORTED_LANGUAGES` for the full list of valid language name strings.

Examples: `"English"`, `"French"`, `"Hindi"`, `"Spanish"`, `"Japanese"`, `"Arabic"`, ...

---

## Quick Start (JavaScript)

```javascript
const ws = new WebSocket('ws://localhost:8765');
const myId = 'alice-' + Math.random().toString(36).slice(2, 6);

ws.onopen = () => {
  ws.send(JSON.stringify({
    type: 'join', room: 'ABC123',
    user_id: myId, name: 'Alice',
    language: 'Hindi', voice_profile: 'alice_voice'
  }));
};

ws.onmessage = ({ data }) => {
  const msg = JSON.parse(data);
  if (msg.type === 'audio') {
    // Play translated audio
    const bytes = Uint8Array.from(atob(msg.data), c => c.charCodeAt(0));
    const blob = new Blob([bytes], { type: 'audio/wav' });
    new Audio(URL.createObjectURL(blob)).play();
  }
};

// Send microphone audio
async function startMic() {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const recorder = new MediaRecorder(stream, { mimeType: 'audio/webm' });
  recorder.ondataavailable = async ({ data }) => {
    if (data.size > 0) {
      const buf = await data.arrayBuffer();
      const b64 = btoa(String.fromCharCode(...new Uint8Array(buf)));
      ws.send(JSON.stringify({ type: 'audio', room: 'ABC123', user_id: myId, data: b64 }));
    }
  };
  recorder.start(1000); // Send 1s chunks
}
```
