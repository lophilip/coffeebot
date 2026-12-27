"""Loads and validates personality.ini and settings.ini."""
from __future__ import annotations

import configparser
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
DATA = ROOT / "data"

EFFORTS = ("low", "medium", "high", "xhigh", "max")
STATES = ("idle", "watching", "thinking", "speaking", "listening", "paused")


# The kokoro_model setting in personality.ini, and the file in models/ for each choice.
VOICE_MODELS = {
    "full": "kokoro-v1.0.onnx",
    "fp16": "kokoro-v1.0.fp16.onnx",
    "int8": "kokoro-v1.0.int8.onnx",
}

KOKORO_VOICES = "voices-v1.0.bin"
# A Piper voice: language, name, quality and, for voices with many speakers, which one.
PIPER_VOICE = re.compile(r"(([a-z]{2}_[A-Z]{2})-(\w+)-(x_low|low|medium|high))(?:-speaker(\d+))?")


class ConfigError(Exception):
    """A settings file is missing or has a bad value. The message is for the user."""


@dataclass(frozen=True)
class Personality:
    name: str
    aliases: tuple[str, ...]
    description: str
    goal: str
    effort: str
    humor: str
    reply_length: str
    face_excuse: str
    limits_excuse: str
    espeak_excuse: str
    engine: str
    kokoro_model: str
    kokoro_voice: str
    piper_voice: str
    espeak_voice: str
    speed: float
    split_long_sentences: bool
    sighs: bool
    offline: str
    status: dict[str, str]


@dataclass(frozen=True)
class Settings:
    camera: str
    width: int
    height: int
    checks_per_second: float
    require_coffee_machine: bool
    linger_seconds: float
    keurig_region: tuple[float, float, float, float] | None  # left, top, width, height
    microphone: str
    speaker: str
    speech_device: str
    gpu_model: str
    cpu_model: str
    name_match: float
    chat_model: str
    chat_effort: str
    vision_model: str
    cooldown_seconds: float
    silence_seconds: float
    leave_seconds: float
    check_interval_seconds: float
    max_checks_per_visit: int
    url: str | None = None  # None: the SDK's default
    api_key: str | None = field(default=None, repr=False)  # None: the SDK looks for a sign-in


class _Reader:
    """Typed access to one .ini file, with errors that name the file and key."""

    def __init__(self, path: Path):
        self.file = path.name
        self.ini = configparser.ConfigParser(interpolation=None)
        try:
            with open(path, encoding="utf-8") as f:
                self.ini.read_file(f)
        except FileNotFoundError:
            sample = path.with_name(path.name + ".sample")
            hint = f". Copy {sample.name} to {path.name} and edit it" if sample.exists() else ""
            raise ConfigError(f"{path} is missing{hint}") from None
        except (configparser.Error, UnicodeDecodeError) as e:
            raise ConfigError(f"{self.file} can't be read: {e}") from None

    def _bad(self, section: str, key: str, why: str) -> ConfigError:
        return ConfigError(f"{self.file}: [{section}] {key} {why}")

    def text(self, section: str, key: str, default: str | None = None) -> str:
        value = " ".join(self.ini.get(section, key, fallback="").split())
        if value:
            return value
        if default is None:
            raise self._bad(section, key, "is missing or empty")
        return default

    def number(self, section: str, key: str, default: float, low: float, high: float) -> float:
        raw = self.text(section, key, str(default))
        try:
            value = float(raw)
        except ValueError:
            raise self._bad(section, key, f"should be a number, not {raw!r}") from None
        if not low <= value <= high:
            raise self._bad(section, key, f"should be between {low:g} and {high:g}, not {raw}")
        return value

    def yes_no(self, section: str, key: str, default: bool) -> bool:
        raw = self.text(section, key, "yes" if default else "no").lower()
        if raw not in self.ini.BOOLEAN_STATES:
            raise self._bad(section, key, f"should be yes or no, not {raw!r}")
        return self.ini.BOOLEAN_STATES[raw]

    def choice(self, section: str, key: str, default: str, options: tuple[str, ...]) -> str:
        raw = self.text(section, key, default).lower()
        if raw not in options:
            raise self._bad(section, key, f"should be one of {', '.join(options)}, not {raw!r}")
        return raw

    def region(self, section: str, key: str) -> tuple[float, float, float, float] | None:
        raw = self.text(section, key, "")
        if not raw:
            return None
        try:
            left, top, width, height = (float(v) for v in raw.split(","))
        except ValueError:
            raise self._bad(section, key, "should be four numbers: left, top, width, height") from None
        if not (0 <= left < 1 and 0 <= top < 1 and 0 < width <= 1 - left and 0 < height <= 1 - top):
            raise self._bad(section, key, "should stay inside the picture (0 to 1)")
        return left, top, width, height

    def url(self, section: str, key: str) -> str | None:
        raw = self.text(section, key, "")
        if raw and not re.fullmatch(r"https?://[^\s/]+(/\S*)?", raw):
            raise self._bad(section, key, f"should be a web address starting with https://, not {raw!r}")
        return raw.rstrip("/") or None

    def secret(self, section: str, key: str) -> str | None:
        """Like text(), but errors never show the value."""
        value = self.text(section, key, "")
        if value and (not value.isascii() or not value.isprintable() or any(c in value for c in " \"'")):
            raise self._bad(section, key, "should hold only the key, without quotes, spaces or other text")
        return value or None


def load_personality(path: Path = ROOT / "personality.ini") -> Personality:
    r = _Reader(path)
    piper_voice = r.text("voice", "piper_voice", "en_US-kusal-medium")
    if not PIPER_VOICE.fullmatch(piper_voice):
        raise r._bad("voice", "piper_voice", f"should look like en_US-kusal-medium, not {piper_voice!r}")
    aliases = r.text("identity", "aliases", "")
    return Personality(
        name=r.text("identity", "name", "coffeebot"),
        aliases=tuple(a.strip() for a in aliases.split(",") if a.strip()),
        description=r.text("personality", "description"),
        goal=r.text("personality", "goal"),
        effort=r.text("personality", "effort", "minimal"),
        humor=r.text("personality", "humor", "dry"),
        reply_length=r.text("personality", "reply_length", "short"),
        face_excuse=r.text("memory", "face_excuse"),
        limits_excuse=r.text("memory", "limits_excuse", "The programmers didn't want me to know any more."),
        espeak_excuse=r.text("memory", "espeak_excuse", ""),
        engine=r.choice("voice", "engine", "kokoro", ("kokoro", "piper", "espeak")),
        kokoro_model=r.choice("voice", "kokoro_model", "full", tuple(VOICE_MODELS)),
        kokoro_voice=r.text("voice", "kokoro_voice", "am_onyx"),
        piper_voice=piper_voice,
        espeak_voice=r.text("voice", "espeak_voice", "en-us"),
        speed=r.number("voice", "speed", 0.9, 0.5, 2.0),
        split_long_sentences=r.yes_no("voice", "split_long_sentences", False),
        sighs=r.yes_no("voice", "sighs", True),
        offline=r.text("canned", "offline", "I can't reach my brain right now."),
        status={s: r.text("status", s, s.upper()) for s in STATES},
    )


def piper_file(voice: str) -> str:
    """The file in models/ for a Piper voice. Its settings are beside it, with .json added."""
    return f"piper-{PIPER_VOICE.fullmatch(voice)[1]}.onnx"


def voice_files(p: Personality) -> list[str]:
    """What the chosen engine needs in models/."""
    if p.engine == "kokoro":
        return [VOICE_MODELS[p.kokoro_model], KOKORO_VOICES]
    if p.engine == "piper":
        return [piper_file(p.piper_voice), piper_file(p.piper_voice) + ".json"]
    return []  # eSpeak comes with its Python package


def load_settings(path: Path = ROOT / "settings.ini") -> Settings:
    example = path.with_name("settings.ini.sample")
    if not path.exists() and example.exists():
        shutil.copyfile(example, path)  # settings.ini is yours and stays out of git
    r = _Reader(path)
    return Settings(
        camera=r.text("camera", "device", "0"),
        width=int(r.number("camera", "width", 1280, 160, 7680)),
        height=int(r.number("camera", "height", 720, 120, 4320)),
        checks_per_second=r.number("camera", "checks_per_second", 4, 0.5, 30),
        require_coffee_machine=r.yes_no("camera", "require_coffee_machine", False),
        linger_seconds=r.number("camera", "linger_seconds", 2, 0, 120),
        keurig_region=r.region("camera", "keurig_region"),
        microphone=r.text("audio", "microphone", ""),
        speaker=r.text("audio", "speaker", ""),
        speech_device=r.choice("speech", "device", "auto", ("auto", "cuda", "cpu")),
        gpu_model=r.text("speech", "gpu_model", "distil-large-v3"),
        cpu_model=r.text("speech", "cpu_model", "small.en"),
        name_match=r.number("speech", "name_match", 0.85, 0.5, 1),
        chat_model=r.text("ai", "chat_model", "claude-opus-5-5"),
        chat_effort=r.choice("ai", "chat_effort", "low", EFFORTS),
        vision_model=r.text("ai", "vision_model", "claude-haiku-5-5"),
        cooldown_seconds=r.number("limits", "cooldown_seconds", 60, 0, 86400),
        silence_seconds=r.number("limits", "silence_seconds", 15, 3, 600),
        leave_seconds=r.number("limits", "leave_seconds", 5, 1, 600),
        check_interval_seconds=r.number("limits", "check_interval_seconds", 5, 1, 600),
        max_checks_per_visit=int(r.number("limits", "max_checks_per_visit", 8, 0, 1000)),
        url=r.url("ai", "url"),
        api_key=r.secret("ai", "api_key"),
    )
