"""Uses the real local models on generated speech and, if present, photos in tests/photos/. Plays nothing."""
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from coffeebot.config import MODELS, ROOT, load_settings, piper_file
from coffeebot.hearing import FRAME, RATE, Segmenter, SpeechFinder, Transcriber, VoiceDetector, heard_name
from coffeebot.voice import Voice

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def ears(whisper):
    s = load_settings(ROOT / "settings.ini.sample")
    return Transcriber(replace(s, speech_device="cpu", cpu_model=whisper)), VoiceDetector()


def test_every_model_is_listed():
    from conftest import WHISPER_MODELS
    from faster_whisper import available_models

    assert set(WHISPER_MODELS) == set(available_models()) - {"large", "turbo"}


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


def test_microphone_to_text_and_speaker(whisper, personality, settings, tmp_path, monkeypatch):
    """The real recording and playback code, with stand-ins for the system's audio programs."""
    import asyncio
    import os
    import time

    from coffeebot.hearing import Microphone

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
    mic = Microphone(replace(settings, speech_device="cpu", cpu_model=whisper), personality, heard.append, problems.append, log.append)
    mic.start()
    deadline = time.monotonic() + 90  # the large models are slow on a CPU
    while not heard and time.monotonic() < deadline:
        time.sleep(0.1)
    mic.stop()
    assert heard and "how is work" in heard[0].lower(), (heard, problems, log)
    assert heard_name(heard[0], personality.name, personality.aliases)
    assert problems[0] is None
    timings = [line for line in log if line.startswith("timing: ")]
    assert "of silence" in timings[0] and "Whisper took" in timings[1]
    assert 0.5 < float(re.search(r"lasted ([-\d.]+)s", timings[0])[1]) < 4  # however fast the sound arrives
    assert mic.speech_ended < time.monotonic() and not any("work" in line for line in timings)
    print("\n".join(timings))

    async def line():
        yield "Fine."

    voice = Voice(personality)
    asyncio.run(voice.say(line(), lambda s: None, sigh_chance=1))
    voice.close()
    assert len((tmp_path / "played.raw").read_bytes()) > 24000 * 2 * 0.2


def understood(personality, settings, **changes):
    """Speak a sentence with this engine and voice, then check a small speech model can make it out."""
    from conftest import WHISPER_MODELS, downloaded_whisper

    for name in WHISPER_MODELS:
        try:
            downloaded_whisper(name)
            break
        except pytest.skip.Exception:
            continue
    else:
        pytest.skip("no speech model is downloaded")
    log = []
    voice = Voice(replace(personality, **changes), log=log.append)
    audio = voice.synthesise("The meeting is on Monday morning.")
    voice.close()
    assert audio is not None, log
    audio = np.interp(np.arange(0, len(audio), 24000 / RATE), np.arange(len(audio)), audio).astype(np.float32)
    text = Transcriber(replace(settings, speech_device="cpu", cpu_model=name))(audio)
    assert "monday morning" in text.lower(), text


def test_every_kokoro_version_can_be_understood(voice_model, personality, settings):
    understood(personality, settings, engine="kokoro", kokoro_model=voice_model)


def test_chosen_piper_voice_can_be_understood(personality, settings):
    if not (MODELS / piper_file(personality.piper_voice)).exists():
        pytest.skip("run scripts/setup_models.py first")
    understood(personality, settings, engine="piper")


@pytest.mark.parametrize("voice", ["en-us", "en-gb"])
def test_espeak_can_be_understood(voice, personality, settings):
    understood(personality, settings, engine="espeak", espeak_voice=voice)


def speaks(personality, **changes):
    log = []
    voice = Voice(replace(personality, **changes), log=log.append)
    audio = voice.synthesise("Hello there, please drink less coffee.")
    voice.close()
    assert audio is not None and 1 < len(audio) / 24000 < 8 and np.abs(audio).max() > 0.02, (changes, log)


def test_every_kokoro_voice_speaks(personality):
    if not (MODELS / "kokoro-v1.0.onnx").exists():
        pytest.skip("run scripts/setup_models.py first")
    names = [v for v in np.load(MODELS / "voices-v1.0.bin").files if v[:3] in ("af_", "am_", "bf_", "bm_")]
    assert len(names) == 28
    for name in names:
        speaks(personality, engine="kokoro", kokoro_model="full", kokoro_voice=name)


def test_every_downloaded_piper_voice_speaks(personality):
    names = [f.name[len("piper-"):-len(".onnx")] for f in MODELS.glob("piper-*.onnx")]
    if not names:
        pytest.skip("run scripts/setup_models.py first")
    for name in names:
        speaks(personality, engine="piper", piper_voice=name)


def test_every_espeak_voice_speaks(personality):
    import espeakng_loader

    characters = [f.name for f in Path(espeakng_loader.get_data_path(), "voices", "!v").iterdir()]
    assert len(characters) > 100
    for name in ("en-us", "en-gb", *(f"en-us+{c}" for c in characters)):
        speaks(personality, engine="espeak", espeak_voice=name)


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
