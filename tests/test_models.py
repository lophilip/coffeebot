"""Uses the real local models on generated speech and, if present, photos in tests/photos/. Plays nothing."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from coffeebot.config import MODELS, ROOT, load_settings
from coffeebot.hearing import FRAME, RATE, Segmenter, SpeechFinder, Transcriber, VoiceDetector, heard_name
from coffeebot.voice import Voice

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def ears():
    s = load_settings(ROOT / "settings.ini.example")
    if not (MODELS / f"whisper-{s.cpu_model}").exists():
        pytest.skip("run scripts/setup_models.py first")
    return Transcriber(replace(s, speech_device="cpu")), VoiceDetector()


def hear(ears, personality, text, noise=0.0):
    """Speak with Kokoro, then run the same path as the microphone."""
    transcriber, detector = ears
    audio = Voice(personality).synthesise(text)
    audio = np.interp(np.arange(0, len(audio), 24000 / RATE), np.arange(len(audio)), audio)
    audio = np.concatenate([np.zeros(RATE), audio, np.zeros(RATE * 2)])
    audio = (audio + np.random.default_rng(0).normal(0, noise, len(audio))).astype(np.float32)
    detector.reset()
    segmenter, heard = Segmenter(), []
    for i in range(0, len(audio) - FRAME, FRAME):
        frame = audio[i : i + FRAME]
        if (utterance := segmenter.feed(frame, detector(frame))) is not None:
            heard.append(transcriber(utterance, personality.name))
    return " ".join(heard)


@pytest.mark.parametrize("noise", [0.0, 0.01])
def test_hears_its_name(ears, personality, noise):
    text = hear(ears, personality, "Hey coffeebot, what are you doing today?", noise)
    assert heard_name(text, personality.name, personality.aliases), text
    assert "doing today" in text.lower()


def test_ignores_ordinary_chatter_and_noise(ears, personality):
    text = hear(ears, personality, "The meeting moved to three, and I really need a coffee first.")
    assert "meeting" in text.lower() and not heard_name(text, personality.name, personality.aliases), text
    transcriber, detector = ears
    detector.reset()
    segmenter = Segmenter()
    hiss = np.random.default_rng(0).normal(0, 0.02, RATE * 5).astype(np.float32)
    assert all(segmenter.feed(hiss[i:i + FRAME], detector(hiss[i:i + FRAME])) is None
               for i in range(0, len(hiss) - FRAME, FRAME))


def test_microphone_to_text_and_speaker(personality, settings, tmp_path, monkeypatch):
    """The real recording and playback code, with stand-ins for the system's audio programs."""
    import asyncio
    import os
    import time

    from coffeebot.hearing import Microphone

    if not (MODELS / f"whisper-{settings.cpu_model}").exists():
        pytest.skip("run scripts/setup_models.py first")
    speech = Voice(personality).synthesise("Hello coffeebot, how is work?")
    speech = np.interp(np.arange(0, len(speech), 24000 / RATE), np.arange(len(speech)), speech)
    audio = np.concatenate([speech, np.zeros(RATE * 2)])
    (tmp_path / "speech.raw").write_bytes((audio * 32767).astype("<i2").tobytes())
    for name, body in (("parec", f"cat {tmp_path}/speech.raw; exec sleep 60"), ("pacat", f"cat > {tmp_path}/played.raw")):
        program = tmp_path / name
        program.write_text(f"#!/bin/sh\n{body}\n")
        program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")

    heard, problems, log = [], [], []
    mic = Microphone(replace(settings, speech_device="cpu"), personality, heard.append, problems.append, log.append)
    mic.start()
    deadline = time.monotonic() + 30
    while not heard and time.monotonic() < deadline:
        time.sleep(0.1)
    mic.stop()
    assert heard and "how is work" in heard[0].lower(), (heard, problems, log)
    assert heard_name(heard[0], personality.name, personality.aliases)
    assert problems[0] is None

    async def line():
        yield "Fine."

    voice = Voice(personality)
    asyncio.run(voice.say(line(), lambda s: None, sigh_chance=1))
    voice.close()
    assert len((tmp_path / "played.raw").read_bytes()) > 24000 * 2 * 0.2


def test_steady_noise_does_not_deafen_it(personality):
    """After 20 minutes beside a fan it stopped noticing ordinary speech, until restarted."""
    rng, n = np.random.default_rng(1), RATE * 60
    spectrum = np.fft.rfft(rng.standard_normal(n)) / np.maximum(np.fft.rfftfreq(n, 1 / RATE), 40)
    fan = np.fft.irfft(spectrum, n)
    fan = (0.001 * fan / fan.std()).astype(np.float32)
    speech = Voice(personality).synthesise("Hey coffeebot, can you hear me?")
    speech = np.interp(np.arange(0, len(speech), 24000 / RATE), np.arange(len(speech)), speech)
    speech = 0.001 * 10 ** (5 / 20) * speech / np.sqrt(np.mean(speech**2))  # 5 dB above the fan
    speech = np.concatenate([speech, np.zeros(RATE * 2)]).astype(np.float32)
    speech += fan[:len(speech)]

    finder = SpeechFinder()

    def hear(audio):
        return [u for i in range(0, len(audio) - FRAME + 1, FRAME) if (u := finder.feed(audio[i:i + FRAME])) is not None]

    assert not any(hear(fan) for _ in range(20))
    assert hear(speech)
