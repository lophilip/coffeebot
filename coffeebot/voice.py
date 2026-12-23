"""Speaks with Kokoro, through the system's audio player."""
from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np

from .config import MODELS, ROOT, Personality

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


class Voice:
    def __init__(self, personality: Personality, speaker: str = "", log: Callable[[str], None] = lambda _: None):
        self.personality = personality
        self.muted = False
        self._speaker = speaker
        self._log = log
        self._kokoro = None
        self._failed = False
        self._worker = ThreadPoolExecutor(1, thread_name_prefix="voice")
        self._player: asyncio.subprocess.Process | None = None

    async def load(self) -> None:
        await asyncio.get_running_loop().run_in_executor(self._worker, self._load)

    def _load(self) -> None:
        if self._kokoro or self._failed:
            return
        try:
            from kokoro_onnx import Kokoro

            self._kokoro = Kokoro(str(MODELS / "kokoro-v1.0.onnx"), str(MODELS / "voices-v1.0.bin"))
            self._log("voice ready")
        except Exception as e:
            self._failed = True
            self._log(f"voice failed to load, captions only: {str(e)[:100]}")

    def synthesise(self, text: str) -> np.ndarray | None:
        """Runs on the worker thread. None if there's no voice, or this text can't be spoken."""
        self._load()
        if not self._kokoro:
            return None
        p = self.personality
        try:
            audio, _ = self._kokoro.create(
                text, voice=p.voice, speed=p.speed, lang="en-gb" if p.voice.startswith("b") else "en-us"
            )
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
                async for text in sentences:
                    audio = None
                    if not self.muted:
                        audio = await loop.run_in_executor(self._worker, self.synthesise, text)
                    ready.put_nowait((text, audio))
            finally:
                ready.put_nowait(None)

        task = asyncio.create_task(prepare())
        first = True
        try:
            while (item := await ready.get()) is not None:
                text, audio = item
                on_sentence(text)  # before any sound, so the microphone is already off
                if first and self.personality.sighs and random.random() < sigh_chance:
                    await self._play(self._sigh())
                first = False
                if audio is not None:
                    await self._play(audio)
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
