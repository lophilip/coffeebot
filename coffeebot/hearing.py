"""Microphone, voice detection, local transcription, and spotting the bot's name."""
from __future__ import annotations

import collections
import ctypes
import difflib
import importlib.util
import queue
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .config import MODELS, Personality, Settings

RATE = 16000
FRAME = 512  # samples per voice-detection step: 32 ms


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower().replace("'", ""))


def heard_name(text: str, name: str, aliases: tuple[str, ...] = (), threshold: float = 0.85) -> bool:
    """Loose match for the name, however the recogniser split or misspelled it."""
    words = _words(text)
    for target in (name, *aliases):
        joined = "".join(_words(target))
        if not joined:
            continue
        needed = threshold if len(joined) >= 5 and target == name else 1.0  # short names and aliases: exact only
        longest = len(_words(target)) + 2
        for size in range(1, longest + 1):
            for i in range(len(words) - size + 1):
                candidate = "".join(words[i : i + size])
                if difflib.SequenceMatcher(None, candidate, joined).ratio() >= needed:
                    return True
    return False


_SILENCE = re.compile(r"\b(shut up|be quiet|stop talking|go away|shush)\b")
_GOODBYE = re.compile(r"\b(good ?bye|bye|see you|see ya|gotta go|got to go|have to go)\b")


def ending(text: str) -> str | None:
    """'quiet' if told to shut up, 'goodbye' for a farewell, otherwise None. Long sentences don't count."""
    words = _words(text)
    if len(words) > 8:
        return None
    plain = " ".join(words)
    if _SILENCE.search(plain):
        return "quiet"
    return "goodbye" if _GOODBYE.search(plain) else None


class Segmenter:
    """Cuts a stream of audio frames into utterances, given each frame's speech probability."""

    def __init__(self, start: float = 0.5, keep: float = 0.35, end_silence: float = 0.8,
                 min_speech: float = 0.25, max_length: float = 20.0, preroll: float = 0.3):
        step = FRAME / RATE
        self._start, self._keep = start, keep
        self._end = round(end_silence / step)
        self._min = round(min_speech / step)
        self._max = round(max_length / step)
        self._pre: collections.deque[np.ndarray] = collections.deque(maxlen=round(preroll / step))
        self.closing_silence = 0.0  # seconds of quiet that ended the last utterance
        self.reset()

    def reset(self) -> None:
        self._pre.clear()
        self._frames: list[np.ndarray] = []
        self._voiced = self._quiet = 0
        self.speaking = False

    def feed(self, frame: np.ndarray, probability: float) -> np.ndarray | None:
        if not self.speaking:
            self._pre.append(frame)
            if probability >= self._start:
                self.speaking = True
                self._frames = list(self._pre)
                self._voiced, self._quiet = 1, 0
            return None
        self._frames.append(frame)
        if probability >= self._keep:
            self._voiced, self._quiet = self._voiced + 1, 0
        else:
            self._quiet += 1
        if self._quiet < self._end and len(self._frames) < self._max:
            return None
        audio = np.concatenate(self._frames) if self._voiced >= self._min else None
        self.closing_silence = self._quiet * FRAME / RATE
        self.reset()
        return audio


class VoiceDetector:
    """Silero VAD (shipped with faster-whisper), run one frame at a time."""

    def __init__(self):
        from faster_whisper.vad import get_vad_model

        self._session = get_vad_model().session
        self.reset()

    def reset(self) -> None:
        self._h = self._c = np.zeros((1, 1, 128), np.float32)
        self._context = np.zeros(64, np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        audio = np.concatenate([self._context, frame])[None]
        out, self._h, self._c = self._session.run(None, {"input": audio, "h": self._h, "c": self._c})
        self._context = frame[-64:]
        return float(out.reshape(-1)[0])


class SpeechFinder:
    """Turns audio frames into utterances.

    The detector remembers what it heard. Hours, or even minutes, of steady background noise build up in that memory
    until quieter speech no longer stands out, so it's cleared after each utterance and regularly while nobody speaks.
    """

    def __init__(self, detector: VoiceDetector | None = None, segmenter: Segmenter | None = None,
                 clear_every: float = 5.0):
        self._detector, self._segmenter = detector or VoiceDetector(), segmenter or Segmenter()
        self._clear_every = round(clear_every * RATE / FRAME)
        self._since_clear = 0

    @property
    def speaking(self) -> bool:
        return self._segmenter.speaking

    @property
    def closing_silence(self) -> float:
        return self._segmenter.closing_silence

    def reset(self) -> None:
        self._segmenter.reset()
        self._clear()

    def _clear(self) -> None:
        self._detector.reset()
        self._since_clear = 0

    def feed(self, frame: np.ndarray) -> np.ndarray | None:
        was_speaking = self.speaking
        audio = self._segmenter.feed(frame, self._detector(frame))
        self._since_clear += 1
        if not self.speaking and (was_speaking or self._since_clear >= self._clear_every):
            self._clear()  # the segmenter keeps its lead-in, so a sentence starting right now isn't clipped
        return audio


def _load_cuda_libraries() -> None:
    """Make pip-installed NVIDIA libraries visible without setting LD_LIBRARY_PATH."""
    for package in ("nvidia.cublas", "nvidia.cudnn"):
        try:
            spec = importlib.util.find_spec(package)
        except ModuleNotFoundError:
            continue
        for folder in (spec.submodule_search_locations or []) if spec else []:
            for lib in sorted(Path(folder, "lib").glob("*.so*")):
                try:
                    ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


class Transcriber:
    """faster-whisper, on the GPU if one works, otherwise the CPU."""

    def __init__(self, settings: Settings, log: Callable[[str], None] = lambda _: None):
        import ctranslate2

        self.where = "cpu"
        if settings.speech_device != "cpu":
            _load_cuda_libraries()
            if ctranslate2.get_cuda_device_count() or settings.speech_device == "cuda":
                try:
                    self._load(settings.gpu_model, "cuda", "int8_float16")
                    self(np.zeros(RATE, np.float32))  # missing libraries only show up on first use
                    self.where = "cuda"
                    return
                except Exception as e:
                    log(f"GPU speech failed, using the CPU: {str(e)[:100]}")
        self._load(settings.cpu_model, "cpu", "int8")

    def _load(self, name: str, device: str, compute: str) -> None:
        from faster_whisper import WhisperModel

        local = MODELS / f"whisper-{name}"
        self._model = WhisperModel(str(local) if local.exists() else name, device=device, compute_type=compute)

    def __call__(self, audio: np.ndarray, hint: str = "") -> str:
        segments, _ = self._model.transcribe(
            audio, language="en", beam_size=1 if self.where == "cpu" else 5,
            condition_on_previous_text=False, hotwords=hint or None,
        )
        # Whisper invents phrases for noise. Those segments score badly on both measures.
        good = [s.text.strip() for s in segments if not (s.no_speech_prob > 0.6 and s.avg_logprob < -0.7)]
        return " ".join(good).strip()


class Microphone:
    """Two threads: one records and finds utterances, the other transcribes them.

    Audio is only ever held in memory.
    """

    def __init__(self, settings: Settings, personality: Personality, on_heard: Callable[[str], None],
                 on_problem: Callable[[str | None], None], log: Callable[[str], None]):
        self._s = settings
        self.name = personality.name
        self._on_heard, self._on_problem, self._log = on_heard, on_problem, log
        # Each utterance comes with when its speech ended and when it was queued.
        self._utterances: queue.Queue[tuple[np.ndarray, float, float] | None] = queue.Queue(maxsize=5)
        self.speech_ended: float | None = None  # for the utterance being handed to on_heard
        self._stop_event = threading.Event()
        self._process: subprocess.Popen | None = None
        self.enabled = True
        self.level = 0.0
        self.someone_talking = False

    def start(self) -> None:
        threading.Thread(target=self._record, daemon=True, name="microphone").start()
        threading.Thread(target=self._transcribe, daemon=True, name="transcriber").start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._process:
            self._process.terminate()
        try:
            self._utterances.put_nowait(None)
        except queue.Full:
            pass

    @property
    def busy(self) -> bool:
        """Someone is mid-sentence, or their last sentence is still being transcribed."""
        return self.someone_talking or not self._utterances.empty()

    def _record(self) -> None:
        finder = SpeechFinder()
        while not self._stop_event.is_set():
            try:
                self._listen(finder)
            except Exception as e:
                self._on_problem(f"microphone: {e}")
            self.level, self.someone_talking = 0.0, False
            self._stop_event.wait(5)

    def _listen(self, finder: SpeechFinder) -> None:
        command = ["parec", "--format=s16le", f"--rate={RATE}", "--channels=1", "--latency-msec=50"]
        if self._s.microphone:
            command.append(f"--device={self._s.microphone}")
        finder.reset()  # nothing from before a dropout belongs to what comes next
        try:
            self._process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            raise RuntimeError("parec is missing, run: sudo apt install pulseaudio-utils") from None
        try:
            working = False
            checking, frames = 0.0, 0
            while data := self._process.stdout.read(FRAME * 2):
                if len(data) < FRAME * 2 or self._stop_event.is_set():
                    break
                if not working:
                    working = True
                    self._on_problem(None)
                frame = np.frombuffer(data, np.int16).astype(np.float32) / 32768
                self.level = float(np.sqrt(np.mean(frame**2)))
                if not self.enabled:
                    if finder.speaking:
                        finder.reset()
                    self.someone_talking = False
                    continue
                was_speaking, before = finder.speaking, time.monotonic()
                audio = finder.feed(frame)
                now = time.monotonic()
                if finder.speaking and not was_speaking:
                    checking, frames = 0.0, 0
                checking, frames = checking + now - before, frames + 1
                self.someone_talking = finder.speaking
                if audio is not None:
                    silence = finder.closing_silence
                    self._log(f"timing: speech lasted {frames * FRAME / RATE - silence:.1f}s, then {silence:.1f}s of "
                              f"silence to be sure it ended (detector: {1000 * checking / frames:.0f} ms per "
                              f"{1000 * FRAME // RATE} ms of sound)")
                    try:
                        self._utterances.put_nowait((audio, now - silence, now))
                    except queue.Full:
                        self._log("speech dropped, transcription is behind")
            if not self._stop_event.is_set():
                raise RuntimeError("stopped, retrying")
        finally:
            self._process.kill()
            self._process.wait()

    def _transcribe(self) -> None:
        try:
            model = Transcriber(self._s, self._log)
            self._log(f"speech recognition ready ({model.where})")
        except Exception as e:
            self._on_problem(f"speech recognition failed to load: {e}")
            return
        while (item := self._utterances.get()) is not None:
            audio, self.speech_ended, queued = item
            try:
                began = time.monotonic()
                text = model(audio, self.name)
                self._log(f"timing: Whisper took {time.monotonic() - began:.1f}s for {len(audio) / RATE:.1f}s of sound "
                          f"({model.where}), after waiting {began - queued:.1f}s for its turn")
                if text:
                    self._on_heard(text)
            except Exception as e:
                self._log(f"transcription failed: {str(e)[:100]}")
