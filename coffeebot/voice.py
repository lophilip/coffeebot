"""Speaks with Kokoro, Piper or eSpeak, through the system's audio player."""
from __future__ import annotations

import asyncio
import ctypes
import functools
import random
import re
import time
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from .config import KOKORO_VOICES, MODELS, PIPER_VOICE, ROOT, VOICE_MODELS, Personality, piper_file

RATE = 24000
SIGHS = ROOT / "sighs"


def make_sigh(seconds: float = 1.1, seed: int | None = None) -> np.ndarray:
    """A breathy falling noise. Used when there are no recordings in sighs/."""
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    spectrum = np.fft.rfft(rng.standard_normal(n))
    hz = np.fft.rfftfreq(n, 1 / RATE)
    shape = np.exp(-((hz - 700) / 500) ** 2) + 0.35 * np.exp(-((hz - 1800) / 700) ** 2)
    breath = np.fft.irfft(spectrum * shape, n)
    t = np.linspace(0, 1, n)
    breath *= np.minimum(t / 0.15, 1) * (1 - t) ** 1.5
    return (0.18 * breath / np.abs(breath).max()).astype(np.float32)


_PAUSE = re.compile(r"(?<=[,;:—–])\s+|(?<=—)(?=\w)|\s+(?=[-–—]\s)")
_JOINING_WORD = re.compile(r"\s+(?=(?:and|but|because|so|which|while|although|or)\s)", re.I)


def split_long(text: str) -> list[str]:
    """Split a long sentence where a speaker would pause.

    The first part is short, so it's ready soon. Later parts are longer, as each is prepared while the last one plays.
    """
    parts, rest, shortest = [], text, 25  # characters: about 1.5 seconds of speech
    while len(rest) > 60:
        longest = 3 * shortest
        places = [m for m in _PAUSE.finditer(rest) if m.start() >= shortest and len(rest) - m.end() >= 15]
        if not places or places[0].start() > longest:  # no pause nearby, so settle for a word like "and"
            words = [m for m in _JOINING_WORD.finditer(rest) if m.start() >= shortest and len(rest) - m.end() >= 15]
            places = sorted(places + words, key=lambda m: m.start())
        if not places:
            break
        parts.append(rest[:places[0].start()])
        rest = rest[places[0].end():]
        shortest = 40
    return [*parts, rest]


# Each engine is loaded by a function that returns another: text and speed in, sound at RATE out.
Speak = Callable[[str, float], np.ndarray]


def _at_our_rate(audio: np.ndarray, rate: int) -> np.ndarray:
    """Change the sample rate to RATE, through the frequency domain so it stays clean."""
    if rate == RATE or not len(audio):
        return audio
    n = round(len(audio) * RATE / rate)
    return (np.fft.irfft(np.fft.rfft(audio), n) * n / len(audio)).astype(np.float32)


def _kokoro(model: str, voice: str) -> Speak:
    from kokoro_onnx import Kokoro

    engine = Kokoro(str(MODELS / VOICE_MODELS[model]), str(MODELS / KOKORO_VOICES))
    language = "en-gb" if voice.startswith("b") else "en-us"
    return lambda text, speed: engine.create(text, voice=voice, speed=speed, lang=language)[0]


def _piper(voice: str) -> Speak:
    from piper_tts import PiperVoice, SynthesisConfig

    engine = PiperVoice.load(str(MODELS / piper_file(voice)))
    speaker = PIPER_VOICE.fullmatch(voice)[5]

    def speak(text: str, speed: float) -> np.ndarray:
        config = SynthesisConfig(speaker_id=int(speaker) if speaker else None, length_scale=1 / speed)
        chunks = list(engine.synthesize(text, syn_config=config))
        return _at_our_rate(np.concatenate([c.audio_float_array for c in chunks]), chunks[0].sample_rate)

    return speak


@functools.cache  # the library can only be started once
def _espeak_library():
    import espeakng_loader

    lib = ctypes.CDLL(espeakng_loader.get_library_path())
    lib.espeak_Synth.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint, ctypes.c_int, ctypes.c_uint,
                                 ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
    # 1: hand the sound over instead of playing it
    rate = lib.espeak_Initialize(1, 0, str(Path(espeakng_loader.get_data_path()).parent).encode(), 0)
    if rate <= 0:
        raise RuntimeError("eSpeak didn't start")
    pieces: list[np.ndarray] = []

    @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.c_void_p)
    def collect(sound, count, events):
        if sound and count > 0:
            pieces.append(np.ctypeslib.as_array(sound, (count,)).copy())
        return 0

    lib.espeak_SetSynthCallback(collect)
    return lib, rate, pieces, collect  # collect has to be kept, or Python frees it


def _espeak(voice: str) -> Speak:
    lib, rate, pieces, _ = _espeak_library()
    base, plus, character = voice.partition("+")
    name = ("en" if base.lower() == "en-gb" else base) + plus + character  # eSpeak calls plain British "en"
    if lib.espeak_SetVoiceByName(name.encode()):
        raise ValueError(f"eSpeak has no voice called {voice}")

    def speak(text: str, speed: float) -> np.ndarray:
        pieces.clear()
        lib.espeak_SetParameter(1, round(175 * speed), 0)  # words a minute
        data = text.encode() + b"\0"
        if lib.espeak_Synth(data, len(data), 0, 1, 0, 1, None, None) or lib.espeak_Synchronize() or not pieces:
            raise RuntimeError("eSpeak made no sound")
        return _at_our_rate(np.concatenate(pieces).astype(np.float32) / 32768, rate)

    return speak


def _choice(p: Personality) -> tuple:
    """The function that loads the chosen engine, and what to load."""
    if p.engine == "piper":
        return _piper, p.piper_voice
    if p.engine == "espeak":
        return _espeak, p.espeak_voice
    return _kokoro, p.kokoro_model, p.kokoro_voice


class Voice:
    def __init__(self, personality: Personality, speaker: str = "", log: Callable[[str], None] = lambda _: None):
        self.personality = personality
        self.muted = False
        self._speaker = speaker
        self._log = log
        self._speak: Speak | None = None
        self._tried: tuple = ()  # the engine and voice last loaded, or that failed to load
        self._worker = ThreadPoolExecutor(1, thread_name_prefix="voice")
        self._player: asyncio.subprocess.Process | None = None

    async def load(self) -> None:
        await asyncio.get_running_loop().run_in_executor(self._worker, self._load)

    def _load(self) -> None:
        choice = _choice(self.personality)  # can change when personality.ini is reloaded
        if choice == self._tried:
            return
        self._tried = choice
        load, *what = choice
        try:
            self._speak = load(*what)
            self._log(f"voice ready ({self.personality.engine}, {', '.join(what)})")
        except Exception as e:
            fallback = "keeping the one in use" if self._speak else "captions only"
            self._log(f"voice failed to load, {fallback}: {str(e)[:100]}")

    def synthesise(self, text: str) -> np.ndarray | None:
        """Runs on the worker thread. None if there's no voice, or this text can't be spoken."""
        self._load()
        if not self._speak:
            return None
        began = time.monotonic()
        try:
            audio = self._speak(text, self.personality.speed)
            self._log(f"timing: generating speech took {time.monotonic() - began:.1f}s for "
                      f"{len(audio) / RATE:.1f}s of sound")
            return audio
        except Exception as e:
            self._log(f"couldn't speak: {str(e)[:100]}")
            return None

    def _sigh(self) -> np.ndarray:
        recordings = sorted(SIGHS.glob("*.wav"))
        if recordings:
            import soundfile

            audio, rate = soundfile.read(random.choice(recordings), dtype="float32", always_2d=True)
            mono = audio.mean(axis=1)
            return np.interp(np.arange(0, len(mono), rate / RATE), np.arange(len(mono)), mono).astype(np.float32)
        return make_sigh()

    async def say(self, sentences: AsyncIterator[str], on_sentence: Callable[[str], None],
                  sigh_chance: float = 0.25) -> None:
        """Speak sentences as they arrive. The next one is prepared while the current one plays."""
        loop = asyncio.get_running_loop()
        ready: asyncio.Queue = asyncio.Queue()  # unbounded, so cancelling can't block on a full queue

        async def prepare() -> None:
            try:
                async for sentence in sentences:
                    for text in split_long(sentence) if self.personality.split_long_sentences else [sentence]:
                        audio = None
                        if not self.muted:
                            audio = await loop.run_in_executor(self._worker, self.synthesise, text)
                        ready.put_nowait((text, audio))
            finally:
                ready.put_nowait(None)

        task = asyncio.create_task(prepare())
        first = True
        went_quiet: float | None = None
        try:
            while (item := await ready.get()) is not None:
                text, audio = item
                if went_quiet is not None and (gap := time.monotonic() - went_quiet) >= 0.1:
                    self._log(f"timing: silent for {gap:.1f}s mid-reply, waiting for the next words")
                on_sentence(text)  # before any sound, so the microphone is already off
                if first and self.personality.sighs and random.random() < sigh_chance:
                    began = time.monotonic()
                    await self._play(self._sigh())
                    self._log(f"timing: sighing before the first words took {time.monotonic() - began:.1f}s")
                first = False
                if audio is not None:
                    await self._play(audio)
                    went_quiet = time.monotonic()
            await task  # re-raise anything that went wrong while generating
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self.hush()

    async def sigh(self) -> None:
        if self.personality.sighs:
            await self._play(self._sigh())

    async def _play(self, audio: np.ndarray) -> None:
        if self.muted:
            return
        command = ["pacat", "--playback", "--format=s16le", f"--rate={RATE}", "--channels=1", "--latency-msec=60"]
        if self._speaker:
            command.append(f"--device={self._speaker}")
        try:
            self._player = await asyncio.create_subprocess_exec(
                *command, stdin=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
            )
            pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
            await self._player.communicate(pcm)
            if self._player.returncode and self._player.returncode > 0:
                self._log("the speaker rejected the audio")
        except OSError as e:
            self._log(f"can't play audio: {e}")
        finally:
            self.hush()
            self._player = None

    def hush(self) -> None:
        """Stop the current sound immediately."""
        if self._player and self._player.returncode is None:
            try:
                self._player.kill()
            except ProcessLookupError:
                pass

    def close(self) -> None:
        self.hush()
        self._worker.shutdown(wait=False, cancel_futures=True)
