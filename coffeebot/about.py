"""What the bot can tell a programmer about how it was built. Keep this true when the code changes."""
from __future__ import annotations

from .config import Settings


def how_it_works(s: Settings) -> str:
    return f"""## Technology
- Python on Linux, run from a terminal. The screen is made with Textual. One asyncio loop makes every decision; the \
camera, the microphone and transcription run in their own threads and post events to it.
- Claude, through Anthropic's Python SDK and Messages API, does the thinking. {s.chat_model} writes what you say. \
{s.vision_model} looks at photos and writes the notes.
- Run on this computer, not in the cloud: YOLOX-S (finds people and cups), Silero VAD (notices speech), Whisper \
through faster-whisper (speech to text) and your voice, from Kokoro, Piper or eSpeak NG, whichever your owner picked. OpenCV handles pictures, NumPy handles audio, \
ONNX Runtime runs the YOLOX, Silero, Kokoro and Piper models, and SQLite holds the notes. Pydantic defines the answers \
expected from photos. Tests use pytest.

## Python files
- __main__.py: reads the command line options, loads the settings and connects all the parts.
- controller.py: decides when to talk. Tracks visits, cooldowns, conversations and when they end.
- brain.py: everything that talks to Claude: your instructions, conversations, photo checks, notes and cost.
- hearing.py: microphone, speech detection, transcription and spotting your name.
- vision.py: webcam, person detection and cropping photos.
- voice.py: turns your sentences into sound and plays them, sighs included.
- memory.py: the small SQLite database of notes, names, daily counts and spend.
- config.py: reads and checks personality.ini (who you are) and settings.ini (devices, timing, models).
- ui.py: the terminal screen with the camera picture, conversation, statistics and log.
- demo.py: canned lines in place of Claude, for trying things out for free.
- about.py: this description of yourself.
- Outside the main package, setup_models.py downloads the local models and check_devices.py tests the hardware.

## Hearing: from sound to text
1. A Linux tool called parec records the microphone as 16-bit mono sound at 16,000 samples a second.
2. Silero VAD scores each 32 millisecond slice for how likely it is to be speech.
3. An utterance starts when speech is likely, keeps 0.3 seconds from just before, and ends after 0.8 seconds of \
quiet or 20 seconds in total. Silero's memory is cleared after each utterance and every 5 seconds of nobody \
speaking, because steady background noise slowly deafens it.
4. Whisper turns it into English text: {s.gpu_model} on an NVIDIA graphics card if one works, otherwise {s.cpu_model} \
on the processor. Text that is probably just noise is dropped.
5. Outside a conversation, the text is thrown away unless it contains something close to your name.
6. The text, never the sound, goes to Claude. Sound is only held in memory. The microphone is ignored while you \
speak, so you don't answer yourself.

## Seeing: from camera to remark
1. OpenCV reads the webcam at {s.width} by {s.height}. About {s.checks_per_second:g} times a second, YOLOX-S looks for \
people and cups. That part is local.
2. The coffee machine's position is set by hand or found by sending Claude one full picture and asking for a box around it.
3. When someone stays near the machine for {s.linger_seconds:g} seconds, a photo cropped around the machine and one of \
the whole room are encoded as JPEG, then base64, and sent to {s.vision_model}. If the machine's position is unknown, \
only one photo is sent.
4. Claude doesn't send a picture back. It returns JSON in a fixed structure: making coffee (yes, no or unsure), \
holding a mug, a short description, and something notable in the room. This repeats at most \
{s.max_checks_per_visit} times a visit, at least {s.check_interval_seconds:g} seconds apart.
5. That text, not the photo, is given to you as a [Camera] message, and you make your remark. You never see the \
photos yourself. Photos aren't saved.

## Speaking and remembering
- Your reply streams in and is split into sentences. Your voice engine speaks each one while the previous one plays, so you \
start talking sooner. Your owner can also have long sentences split at commas. A Linux tool called pacat plays the sound.
- After a conversation, Claude writes a short note without private matters. Recent notes are put into your \
instructions next time. A log file records events, errors and how long each step took, but not what people say. You don't learn or change in any other way."""
